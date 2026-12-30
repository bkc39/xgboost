// Damages saved models at random, then loads and uses each in a process of its
// own: a damaged model may raise an error, or do something else, but not crash.
//
// XGBCOMPAT_DAMAGED_MODELS is how many, and XGBCOMPAT_FIRST_DAMAGE the first.
#include <gtest/gtest.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "xgbcompat/support/fixtures.hpp"
#include "xgbcompat/support/models.hpp"
#include "xgbcompat/support/saved_models.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace {

using namespace xgbcompat_test_support;

constexpr rlim_t kMemory = rlim_t{8} << 30;
constexpr unsigned kSeconds = 60;

const std::vector<Kind> kKinds = {
    {"gbtree", 1, 4, {}},
    {"gbtree", 3, 2, {{"num_parallel_tree", "2"}}},
    {"gbtree", 1, 4, {{"tree_method", "exact"}, {"gamma", "2"}}},
    {"gbtree", 3, 4, {{"multi_strategy", "multi_output_tree"}}},
    {"dart", 1, 4, kDropTrees},
    {"gblinear", 1, 4, {}},
};
const std::size_t kCategorical = kKinds.size();

// The names of the numbers that XGBoost uses as an index or as a size.
const std::vector<std::string> kNames = {
    "left_children",     "right_children",      "parents",
    "split_indices",     "default_left",        "split_type",
    "categories",        "categories_nodes",    "categories_sizes",
    "leaf_weights",      "categories_segments", "tree_info",
    "iteration_indptr",  "num_feature",         "num_nodes",
    "num_deleted",       "size_leaf_vector",    "num_trees",
    "num_parallel_tree", "num_class",           "num_target",
};

using Random = std::mt19937;

std::size_t below(Random& random, std::size_t n) {
  return random() % n;
}

template <typename T>
const T& one_of(Random& random, const std::vector<T>& values) {
  return values[below(random, values.size())];
}

RegressionFixture make_data() {
  constexpr std::uint64_t kRows = 60;
  constexpr std::uint64_t kColumns = 4;
  Random random(1);
  RegressionFixture data{{}, {}, kRows, kColumns};
  for (std::uint64_t i = 0; i < kRows; ++i) {
    const auto category = static_cast<float>(below(random, 6));
    data.features.insert(data.features.end(),
                         {category, static_cast<float>(below(random, 100)),
                          static_cast<float>(below(random, 5)),
                          static_cast<float>(below(random, 1000))});
    data.labels.push_back(data.features[i * kColumns + 1] +
                          10 * static_cast<float>(below(random, 9)) *
                              static_cast<float>(category == 2));
  }
  return data;
}

void write_file(const std::string& path, const std::string& contents) {
  std::ofstream(path, std::ios::binary) << contents;
}

std::string read_file(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(file), {}};
}

std::string path_of(std::size_t kind, const std::string& format) {
  return make_temp_path(("." + std::to_string(kind) + "." + format).c_str());
}

void set_categorical(xgb_dmatrix_t data) {
  std::vector<const char*> types = {"c", "q", "q", "q"};
  xgb_dmatrix_set_str_feature_info(data, "feature_type", types.data(),
                                   types.size());
}

// The bins that trained the models, so that a search goes on to the last node.
xgb_dmatrix_t make_bins(const RegressionFixture& f, bool categorical) {
  xgb_dmatrix_t proxy = xgb_proxy_dmatrix_create();
  if (categorical)
    set_categorical(proxy);
  xgb_dmatrix_t bins = xgb_quantile_dmatrix_create_from_dense(
      proxy, nullptr, f.features.data(), f.nrow, f.ncol,
      R"({"missing":-1.0,"max_bin":256,"nthread":1})");
  xgb_dmatrix_free(proxy);
  return bins;
}

void save_models() {
  for (std::size_t kind = 0; kind <= kCategorical; ++kind) {
    const bool categorical = kind == kCategorical;
    const Model model(categorical ? Kind{.rounds = 0} : kKinds[kind],
                      make_data());
    if (categorical) {
      set_categorical(model.dtrain);
      for (int i = 0; i < 4; ++i)
        xgb_booster_update_one_iter(model.booster, i, model.dtrain);
    }
    for (const auto& format : kFormats) {
      write_file(path_of(kind, format), save(model.booster, format));
    }
  }
}

void change_element(std::string& saved, const std::vector<Element>& elements,
                    bool json, Random& random) {
  if (elements.empty())
    return;
  const Element element = one_of(random, elements);
  const Element other = one_of(random, elements);
  const auto count = static_cast<std::int64_t>(elements.size());
  if (below(random, 3) == 0) {
    if (json || element.size == other.size)
      saved.replace(element.at, element.size,
                    saved.substr(other.at, other.size));
    return;
  }
  const auto value = one_of<std::int64_t>(
      random,
      {-1, 0, 1, 2, 3, count - 1, count, count + 1, 100, 1 << 24, INT32_MAX,
       INT32_MIN, static_cast<std::int64_t>(random()) - INT32_MAX});
  set_element(saved, element, value, json);
}

void change_number(std::string& saved, bool json, Random& random) {
  const auto found = places(saved, one_of(random, kNames), json);
  if (found.empty())
    return;
  const std::size_t at = one_of(random, found);
  if (saved[at] == '[') {
    change_element(saved, elements(saved, at, json), json, random);
  } else {
    const std::size_t digit = saved.find_first_of("0123456789", at);
    saved[digit] = static_cast<char>('0' + below(random, 10));
  }
}

std::string damaged(std::string saved, bool json, Random& random) {
  switch (below(random, 8)) {
    case 0:
      saved.resize(below(random, saved.size()));
      break;
    case 1:
      for (int i = 0; i < 8; ++i)
        saved[below(random, saved.size())] = static_cast<char>(random());
      break;
    case 2:
    case 3:
      for (std::size_t i = 1 + below(random, 3); i > 0; --i)
        saved[below(random, saved.size())] ^=
            static_cast<char>(1U << below(random, 8));
      break;
    default:
      for (std::size_t i = 1 + below(random, 2); i > 0; --i)
        change_number(saved, json, random);
  }
  return saved;
}

using Report = std::function<void(const std::string&)>;

void predict_all(xgb_booster_t booster, xgb_dmatrix_t data,
                 const Report& doing) {
  for (const int output : {XGB_OUTPUT_VALUE, XGB_OUTPUT_MARGIN, XGB_OUTPUT_LEAF,
                           XGB_OUTPUT_CONTRIBS, XGB_OUTPUT_APPROX_CONTRIBS,
                           XGB_OUTPUT_INTERACTIONS}) {
    doing("predict " + std::to_string(output));
    predicted(1 << 16, [&](auto... out) {
      return xgb_booster_predict(booster, output, 0, 0, data, 0, out...);
    });
  }
}

void use(xgb_booster_t booster, xgb_dmatrix_t data, xgb_dmatrix_t bins,
         const Report& doing) {
  predict_all(booster, data, doing);
  for (const Range rounds : {Range{0, 0}, {1, 3}, {3, 1U << 31}}) {
    doing("find a split in a bin from round " + std::to_string(rounds.begin));
    int kind = 0;
    std::uint64_t feature = 0;
    float value = 0.0f;
    xgb_booster_find_split_in_bin(booster, rounds.begin, rounds.end, bins,
                                  &kind, &feature, &value);
  }
  std::uint64_t size = 0;
  std::uint64_t count = 0;
  for (const auto* format : {"text", "json", "dot"}) {
    doing(std::string("dump ") + format);
    xgb_booster_dump_model(booster, format, 1, 0, nullptr, &size, &count);
  }
  for (const auto* kind : {"weight", "gain", "cover"}) {
    doing(std::string("score ") + kind);
    std::uint64_t shape[XGB_MAX_PREDICTION_DIM] = {};
    std::uint64_t dim = XGB_MAX_PREDICTION_DIM;
    const std::string config =
        std::string(R"({"importance_type":")") + kind + R"("})";
    xgb_booster_feature_score(booster, config.c_str(), 0, nullptr, &size,
                              &count, XGB_MAX_PREDICTION_DIM, &shape[0], &dim,
                              0, nullptr, &count);
  }
  doing("save");
  xgb_booster_save_model_to_buffer(booster, R"({"format":"ubj"})", 0, nullptr,
                                   &size);
  xgb_booster_serialize_to_buffer(booster, 0, nullptr, &size);
  doing("slice");
  if (xgb_booster_t slice = xgb_booster_slice(booster, 0, 2, 1)) {
    predict_all(slice, data, doing);
    xgb_booster_free(slice);
  }
}

void train(xgb_booster_t booster, xgb_dmatrix_t data, const Report& doing) {
  int rounds = 0;
  xgb_booster_boosted_rounds(booster, &rounds);
  xgb_booster_update_one_iter(booster, rounds, data);
  predict_all(booster, data, doing);
}

void load_and_use(const std::string& saved, const std::string& format,
                  bool categorical, const Report& doing) {
  xgb_set_global_config(R"({"verbosity":0})");
  RegressionFixture fixture = make_data();
  for (std::size_t i = 0; i < fixture.labels.size(); ++i)
    fixture.labels[i] = static_cast<float>(i % 3);
  xgb_dmatrix_t data = make_train_matrix(fixture);
  if (categorical)
    set_categorical(data);
  xgb_dmatrix_t bins = make_bins(fixture, categorical);
  if (!bins)
    std::abort();
  doing("load");
  xgb_booster_t booster = xgb_booster_create(&data, 1);
  if (load_into(booster, saved, format) != 0) {
    doing("refused");
    return;
  }
  use(booster, data, bins, doing);
  doing("train");
  train(booster, data, doing);
  for (const std::string updater : {"refresh", "prune"}) {
    doing("update by " + updater);
    booster = xgb_booster_create(&data, 1);
    load_into(booster, saved, format);
    xgb_booster_set_params(
        booster, params_json({{"process_type", "update"}, {"updater", updater}})
                     .c_str());
    xgb_booster_update_one_iter(booster, 0, data);
  }
  doing("used");
}

struct Outcome {
  std::string last;
  int status;
};

template <typename F>
Outcome in_child(const F& run) {
  int ends[2];
  if (pipe(&ends[0]) != 0)
    std::abort();
  std::cout.flush();
  const pid_t child = fork();
  if (child == 0) {
    close(ends[0]);
    alarm(kSeconds);
    run([&](const std::string& what) {
      const std::string line = what + "\n";
      if (write(ends[1], line.data(), line.size()) < 0)
        std::abort();
    });
    _exit(0);
  }
  close(ends[1]);
  std::string lines;
  char buffer[4096];
  for (ssize_t n = 0; (n = read(ends[0], &buffer[0], sizeof buffer)) > 0;)
    lines.append(&buffer[0], static_cast<std::size_t>(n));
  close(ends[0]);
  Outcome outcome{"nothing", 0};
  waitpid(child, &outcome.status, 0);
  if (!lines.empty()) {
    lines.pop_back();
    outcome.last = lines.substr(lines.rfind('\n') + 1);
  }
  return outcome;
}

std::uint32_t setting(const char* name, std::uint32_t otherwise) {
  const char* value = std::getenv(name);
  return value ? static_cast<std::uint32_t>(std::stoul(value)) : otherwise;
}

Outcome outcome_of(const std::string& saved, const std::string& format,
                   std::size_t kind) {
  return in_child([&](const Report& doing) {
    const rlimit limit{kMemory, kMemory};
    setrlimit(RLIMIT_AS, &limit);
    load_and_use(saved, format, kind == kCategorical, doing);
  });
}

int unusable_models() {
  int count = 0;
  for (std::size_t kind = 0; kind <= kCategorical; ++kind) {
    for (const auto& format : kFormats) {
      const Outcome outcome =
          outcome_of(read_file(path_of(kind, format)), format, kind);
      if (outcome.status != 0 || outcome.last != "used") {
        ++count;
        std::cerr << "model " << kind << " as " << format << " without damage"
                  << " stopped at: " << outcome.last << "\n";
      }
    }
  }
  return count;
}

int crashes(std::uint32_t first, std::uint32_t count) {
  int crashes = 0;
  std::map<std::string, int> ends;
  for (std::uint32_t seed = first; seed < first + count; ++seed) {
    Random random(seed);
    const std::size_t kind = below(random, kCategorical + 1);
    const std::string& format = one_of(random, kFormats);
    const std::string saved =
        damaged(read_file(path_of(kind, format)), format == "json", random);
    const Outcome outcome = outcome_of(saved, format, kind);
    if (outcome.status == 0) {
      ++ends[outcome.last];
      continue;
    }
    ++crashes;
    const std::string path = make_temp_path(
        (".damage" + std::to_string(seed) + "." + format).c_str());
    write_file(path, saved);
    std::cerr << "damage " << seed << " to model " << kind
              << " ended the process (status " << outcome.status
              << ") at: " << outcome.last << "; it is in " << path << "\n";
  }
  std::cerr << count << " damaged models: " << ends["refused"] << " refused, "
            << ends["used"] << " used, " << crashes << " crashes\n";
  return crashes;
}

// This process runs nothing of XGBoost, whose threads a fork would lose.
[[noreturn]] void damage_models() {
  in_child([](const Report&) { save_models(); });
  const int unusable = unusable_models();
  const int crashed = crashes(setting("XGBCOMPAT_FIRST_DAMAGE", 0),
                              setting("XGBCOMPAT_DAMAGED_MODELS", 300));
  for (std::size_t kind = 0; kind <= kCategorical; ++kind) {
    for (const auto& format : kFormats)
      std::remove(path_of(kind, format).c_str());
  }
  _exit(unusable + crashed == 0 ? 0 : 1);
}

TEST(XgbDamagedModelsDeathTest, NoneEndsTheProcess) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(damage_models(), testing::ExitedWithCode(0), " 0 crashes");
}

}  // namespace
