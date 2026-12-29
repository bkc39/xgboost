#include <gtest/gtest.h>
#include <sys/stat.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "xgbcompat/support/fixtures.hpp"
#include "xgbcompat/support/models.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace {

using namespace xgbcompat_test_support;

const Kind kMultiOutput{
    "gbtree", 3, 4, {{"multi_strategy", "multi_output_tree"}}};

const std::vector<std::string> kFormats = {"json", "ubj", "snapshot"};

const std::vector<std::string> kNewFields = {"leaf_weights", "loss_changes",
                                             "sum_hessian"};

std::string save(xgb_booster_t booster, const std::string& format) {
  const std::string config = R"({"format":")" + format + R"("})";
  const auto fill = [&](std::uint64_t capacity, char* out, std::uint64_t* len) {
    return format == "snapshot"
               ? xgb_booster_serialize_to_buffer(booster, capacity, out, len)
               : xgb_booster_save_model_to_buffer(booster, config.c_str(),
                                                  capacity, out, len);
  };
  std::uint64_t len = 0;
  EXPECT_EQ(fill(0, nullptr, &len), 2) << xgb_last_error();
  std::string saved(len, '\0');
  EXPECT_EQ(fill(saved.size(), saved.data(), &len), 0) << xgb_last_error();
  return saved;
}

// Of the same length, so that the binary formats stay valid.
std::string without_field(std::string saved, const std::string& field) {
  std::string other = field;
  other.back() = '_';
  std::size_t at = 0;
  while ((at = saved.find(field, at)) != std::string::npos) {
    saved.replace(at, field.size(), other);
  }
  return saved;
}

// The error, which is empty if there was none.
std::string load(const std::string& saved, const std::string& format) {
  xgb_booster_t booster = xgb_booster_create(nullptr, 0);
  const int status = format == "snapshot"
                         ? xgb_booster_unserialize_from_buffer(
                               booster, saved.data(), saved.size())
                         : xgb_booster_load_model_from_buffer(
                               booster, saved.data(), saved.size());
  std::string error = status == 0 ? "" : xgb_last_error();
  xgb_booster_free(booster);
  return error;
}

std::string load_file(const std::string& saved, const std::string& suffix) {
  const std::string path = make_temp_path(suffix.c_str());
  std::ofstream(path, std::ios::binary) << saved;
  xgb_booster_t booster = xgb_booster_create(nullptr, 0);
  const int status = xgb_booster_load_model(booster, path.c_str());
  std::string error = status == 0 ? "" : xgb_last_error();
  xgb_booster_free(booster);
  std::remove(path.c_str());
  return error;
}

bool is_refusal(const std::string& error) {
  return error.find("multi-output trees of an older XGBoost") !=
         std::string::npos;
}

TEST(XgbModelCheckTest, MultiOutputTreesWithoutAFieldAreRefused) {
  const Model m(kMultiOutput);
  for (const auto& format : kFormats) {
    const std::string saved = save(m.booster, format);
    EXPECT_EQ(load(saved, format), "") << format;
    for (const auto& field : kNewFields) {
      EXPECT_TRUE(is_refusal(load(without_field(saved, field), format)))
          << format << " " << field;
    }
  }
}

TEST(XgbModelCheckTest, FilesAreRefusedWhateverTheirNames) {
  const Model m(kMultiOutput);
  for (const std::string format : {"json", "ubj"}) {
    const std::string saved = save(m.booster, format);
    for (const std::string& suffix : {"." + format, std::string("_model")}) {
      EXPECT_EQ(load_file(saved, suffix), "") << format << suffix;
      EXPECT_TRUE(
          is_refusal(load_file(without_field(saved, "leaf_weights"), suffix)))
          << format << suffix;
    }
  }
}

TEST(XgbModelCheckTest, TreesInsideAnOldDartBoosterAreFound) {
  EXPECT_TRUE(is_refusal(
      load(R"({"learner":{"gradient_booster":{"gbtree":{"model":{"trees":[)"
           R"({"tree_param":{"size_leaf_vector":"3"}}]}},"name":"dart"}}})",
           "json")));
}

TEST(XgbModelCheckTest, SpacesInJsonHideNothing) {
  const Model m(kMultiOutput);
  std::string spaced;
  for (const char c : save(m.booster, "json")) {
    spaced += c;
    if (c == '{' || c == '}' || spaced.ends_with("\":"))
      spaced += " \n\t";
  }
  EXPECT_EQ(load(spaced, "json"), "");
  EXPECT_TRUE(is_refusal(load(without_field(spaced, "leaf_weights"), "json")));
}

TEST(XgbModelCheckTest, WordsInNamesAndAttributesAreNotFields) {
  const std::string text =
      R"(\"}],"trees":[{"tree_param":{"size_leaf_vector":"3"}}]\)";
  for (const std::uint64_t outputs : std::vector<std::uint64_t>{1, 3}) {
    const Model m(Kind{"gbtree", outputs, 4, kMultiOutput.params});
    for (const auto& key : {std::string("trees"), text}) {
      ASSERT_EQ(xgb_booster_set_attr(m.booster, key.c_str(), text.c_str()), 0);
    }
    ASSERT_EQ(xgb_booster_set_attr(m.booster, "leaf_weights", "1"), 0);
    for (const auto& format : kFormats) {
      const std::string saved = save(m.booster, format);
      EXPECT_EQ(load(saved, format), "") << format;
      EXPECT_EQ(is_refusal(load(without_field(saved, "leaf_weights"), format)),
                outputs > 1)
          << format;
    }
  }
}

constexpr char kDamaged[] = "the model is damaged or cut off at byte ";
constexpr char kNoObject[] = "the model is neither JSON nor UBJSON";

bool has(const std::string& error, const std::string& part) {
  return error.find(part) != std::string::npos;
}

std::string big_endian(std::uint64_t n) {
  std::string bytes;
  for (int shift = 56; shift >= 0; shift -= 8) {
    bytes += static_cast<char>((n >> shift) & 0xff);
  }
  return bytes;
}

std::string counted(std::uint64_t n) {
  return "L" + big_endian(n);
}

std::string text(const std::string& s) {
  return counted(s.size()) + s;
}

std::string repeated(const std::string& s, std::size_t n) {
  std::string all;
  for (std::size_t i = 0; i < n; ++i) {
    all += s;
  }
  return all;
}

TEST(XgbModelCheckTest, WhatIsCutOffIsRefused) {
  const Model m(Kind{"gbtree", 1, 1});
  for (const auto& format : kFormats) {
    const std::string saved = save(m.booster, format);
    for (std::size_t size = 2; size < saved.size(); size += 7) {
      const std::string cut = saved.substr(0, size);
      const std::string error = load(cut, format);
      EXPECT_FALSE(error.empty()) << format << size;
      // XGBoost looks for the rest of this one.
      if (format != "json" || !cut.ends_with('}')) {
        EXPECT_TRUE(has(error, kDamaged)) << format << size << error;
      }
    }
  }
}

TEST(XgbModelCheckTest, SizesPastTheEndAreRefused) {
  const std::vector<std::pair<std::string, int>> documents = {
      {"{" + counted(9), 10},
      {"{" + counted(UINT64_MAX) + "abc", 10},
      {"{" + text("a") + "S" + counted(1ULL << 62) + "abc}", 21},
      {"{" + text("a") + "[$d#" + counted(1ULL << 62) + "1234}", 24},
      {"{" + text("a") + "[$d#" + counted(2) + "1234}", 24},
      {"{" + text("a") + "[#" + counted(1ULL << 40) + "Z}", 22},
      {"{" + text("a") + "d12", 11},
      {"{" + text("a") + "[Z", 13},
      {"{" + text("a") + "Hx}", 11}};
  for (const auto& [document, at] : documents) {
    const std::string problem = kDamaged + std::to_string(at);
    for (const std::string format : {"ubj", "snapshot"}) {
      EXPECT_TRUE(load(document, format).ends_with(problem))
          << load(document, format) << " instead of " << problem;
    }
    for (const auto* suffix : {".ubj", "_model"}) {
      EXPECT_TRUE(load_file(document, suffix).ends_with(problem)) << problem;
    }
  }
}

TEST(XgbModelCheckTest, DeepNestingIsRefused) {
  constexpr std::size_t kDeep = 200000;
  const std::string open = "{" + text("a");
  const std::vector<std::pair<std::string, std::string>> documents = {
      {R"({"a":)" + repeated("[", kDeep), "json"},
      {R"({"a":)" + repeated("[", kDeep) + repeated("]", kDeep) + "}", "json"},
      {repeated(R"({"a":)", kDeep) + "1" + repeated("}", kDeep), "json"},
      {R"({"learner":[{"b":2}, )" + repeated("[", kDeep) + "}", "json"},
      {open + repeated("[", kDeep), "ubj"},
      {open + repeated("[#" + counted(1), kDeep) + "Z}", "ubj"},
      {repeated(open, kDeep) + "Z" + repeated("}", kDeep), "ubj"},
      {repeated(open, kDeep) + "Z" + repeated("}", kDeep), "snapshot"}};
  for (const auto& [document, format] : documents) {
    EXPECT_TRUE(has(load(document, format), "nested more than 64 deep"))
        << format << load(document, format).substr(0, 200);
  }
}

// XGBoost looks for "version" only after it has read all of the document.
TEST(XgbModelCheckTest, EveryValueThatXgboostReadsPasses) {
  const std::string deepest = repeated("[", 63);
  std::vector<std::string> documents = {
      R"({"a" :[] , "b":{ },"c":[1 , -2.5e+3, NaN,-Infinity,true,false,null]})",
      R"({"a":"]}\\", "\"[{":["\"", "\\"], "\u12":1})",
      R"({"learner":[1], "Model":3})",
      R"({"learner":{"gradient_booster":{"model":{"trees":7}}}})",
      R"({"learner":{"gradient_booster":{"model":{"trees":[4,)"
      R"({"tree_param":{"size_leaf_vector":2}}]}}}})",
      R"({"a":)" + deepest + repeated("]", 63) + "}"};
  for (const std::string& value :
       std::vector<std::string>{"Z",
                                "T",
                                "F",
                                "i1",
                                "U1",
                                "C1",
                                "I12",
                                "l1234",
                                "d1234",
                                "L12345678",
                                "D12345678",
                                "S" + text("}{\"["),
                                "{}",
                                "[]",
                                "[ZT]",
                                "[#" + counted(2) + "ZT",
                                "[#" + counted(0),
                                "[$d#" + counted(2) + "12345678",
                                "[$D#" + counted(1) + "12345678",
                                "[$i#" + counted(3) + "123",
                                "[$U#" + counted(3) + "123",
                                "[$I#" + counted(1) + "12",
                                "[$l#" + counted(1) + "1234",
                                "[$L#" + counted(0),
                                deepest + repeated("]", 63)}) {
    documents.push_back("{" + text("a") + value + text("b") + value + "}");
    documents.push_back("{" + text("learner") + value + "}after");
  }
  for (const auto& document : documents) {
    const std::string error = load(document, "ubj");
    EXPECT_FALSE(has(error, "invalid argument")) << error << document;
    EXPECT_FALSE(has(error, "character position")) << error << document;
    EXPECT_FALSE(error.empty()) << document;
  }
}

TEST(XgbModelCheckTest, AnObjectThatIsNoModelIsLeftToXgboost) {
  for (const std::string garbage : {"{", "{}", "{ ", "{x", "{\x01\x02"}) {
    for (const std::string format : {"ubj", "snapshot"}) {
      const std::string error = load(garbage, format);
      EXPECT_FALSE(error.empty()) << garbage;
      EXPECT_FALSE(has(error, "invalid argument: ")) << error;
    }
  }
  EXPECT_TRUE(has(load(R"({"a":1 "b"})", "json"), "character position"));
}

// The second byte is that of a UBJSON object.
std::string deep_array() {
  return "[" + counted(0) + repeated("[", 1000000);
}

TEST(XgbModelCheckTest, WhatIsNoObjectIsRefused) {
  const Model m(Kind{"gbtree", 1, 1});
  for (const std::string& document : std::vector<std::string>{
           "xx", "[1]", R"("a")", " " + save(m.booster, "json"),
           R"(["a",)" + repeated("[", 1000000), deep_array()}) {
    for (const std::string format : {"ubj", "snapshot"}) {
      EXPECT_TRUE(has(load(document, format), kNoObject))
          << document.substr(0, 20);
    }
    for (const auto* suffix : {".json", ".ubj", "_model"}) {
      EXPECT_TRUE(has(load_file(document, suffix), "Invalid model format"))
          << document.substr(0, 20);
    }
  }
  EXPECT_TRUE(has(load("binf", "ubj"), kNoObject));
  EXPECT_TRUE(has(load_file("binf", ".ubj"), "The binary format"));
}

// XGBoost 3.0.5 read a pipe whose name had no extension.
TEST(XgbModelCheckTest, APipeIsReadOnce) {
  const Model m(Kind{"gbtree", 1, 1});
  const std::string saved = save(m.booster, "ubj");
  const auto load_pipe = [](const std::string& contents) {
    const std::string path = make_temp_path(".pipe");
    EXPECT_EQ(mkfifo(path.c_str(), 0600), 0);
    std::thread writer(
        [&] { std::ofstream(path, std::ios::binary) << contents; });
    xgb_booster_t booster = xgb_booster_create(nullptr, 0);
    const int status = xgb_booster_load_model(booster, path.c_str());
    std::string error = status == 0 ? "" : xgb_last_error();
    writer.join();
    xgb_booster_free(booster);
    std::remove(path.c_str());
    return error;
  };
  EXPECT_EQ(load_pipe(saved), "");
  EXPECT_TRUE(has(load_pipe(saved.substr(0, 100)), kDamaged));
  EXPECT_TRUE(has(load_pipe(""), "the buffer is empty"));
  EXPECT_TRUE(has(load_pipe(deep_array()), kNoObject));
}

TEST(XgbModelCheckTest, AFileThatCannotBeReadIsLeftToXgboost) {
  xgb_booster_t booster = xgb_booster_create(nullptr, 0);
  for (const char* path : {"no-such-model.ubj", ".", "/dev/null"}) {
    EXPECT_EQ(xgb_booster_load_model(booster, path), 1) << path;
    EXPECT_FALSE(has(xgb_last_error(), "invalid argument: "))
        << xgb_last_error();
  }
  xgb_booster_free(booster);
}

}  // namespace
