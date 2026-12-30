#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "xgbcompat/support/fixtures.hpp"
#include "xgbcompat/support/models.hpp"
#include "xgbcompat/support/saved_models.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace {

using namespace xgbcompat_test_support;

constexpr std::int64_t kPruned = std::numeric_limits<std::int32_t>::max();
constexpr std::size_t kLast = std::numeric_limits<std::size_t>::max();

const Kind kOneOutput{"gbtree", 1, 4, {}};
const Kind kThreeOutputs{"gbtree", 3, 2, {}};
const Kind kVectorLeaf{
    "gbtree", 3, 2, {{"multi_strategy", "multi_output_tree"}}};

// The first column has categories.
struct Categorical : Model {
  Categorical() : Model(Kind{.rounds = 0}, with_categories()) {
    std::vector<const char*> types = {"c", "q", "q"};
    EXPECT_EQ(xgb_dmatrix_set_str_feature_info(dtrain, "feature_type",
                                               types.data(), types.size()),
              0);
    for (int i = 0; i < 2; ++i) {
      EXPECT_EQ(xgb_booster_update_one_iter(booster, i, dtrain), 0)
          << xgb_last_error();
    }
  }

  static RegressionFixture with_categories() {
    RegressionFixture data = make_regression_fixture();
    for (std::size_t i = 0; i < data.nrow; ++i) {
      data.features[i * data.ncol] = static_cast<float>(i % 4);
      data.labels[i] = static_cast<float>(i % 4 == 2) * 10;
    }
    return data;
  }
};

// The number at `index` of the field that has this name for the `place`th time.
struct Change {
  std::string field;
  std::size_t place;
  std::size_t index;
  std::int64_t value;
};

std::string changed(std::string saved, const Change& change, bool json) {
  const std::size_t at = places(saved, change.field, json).at(change.place);
  const auto numbers = elements(saved, at, json);
  const auto number =
      change.index == kLast ? numbers.back() : numbers.at(change.index);
  set_element(saved, number, change.value, json);
  return saved;
}

// A snapshot has the settings of training before its model.
struct Setting {
  std::string field;
  std::size_t place;
  std::string value;
};

std::string with_setting(std::string saved, const Setting& setting, bool json) {
  auto found = places(saved, setting.field, json);
  std::erase_if(found, [model = places(saved, "Model", json)](std::size_t at) {
    return !model.empty() && at < model.front();
  });
  const std::size_t at = found.at(setting.place);
  if (json) {
    saved.replace(at + 1, saved.find('"', at + 1) - at - 1, setting.value);
  } else {
    const auto size = static_cast<unsigned char>(saved.at(at + 9));
    saved.replace(at + 2, 8 + size,
                  big_endian(setting.value.size()) + setting.value);
  }
  return saved;
}

void expect_damaged(const std::string& saved, const std::string& format,
                    const std::string& problem) {
  const std::string error = load(saved, format);
  EXPECT_NE(error.find("invalid argument: the model is damaged: " + problem),
            std::string::npos)
      << format << ": " << error.substr(0, 300) << "\ninstead of " << problem;
}

void expect_sound(const Model& m) {
  for (const auto& format : kFormats)
    EXPECT_EQ(load(save(m.booster, format), format), "") << format;
}

using Problems = std::vector<std::pair<Change, std::string>>;

void expect_problems(const Model& m, const Problems& problems) {
  for (const auto& format : kFormats) {
    const std::string saved = save(m.booster, format);
    ASSERT_EQ(load(saved, format), "") << format;
    for (const auto& [change, problem] : problems)
      expect_damaged(changed(saved, change, format == "json"), format, problem);
  }
}

using SettingProblems = std::vector<std::pair<Setting, std::string>>;

void expect_problems(const Model& m, const SettingProblems& problems) {
  for (const auto& format : kFormats) {
    const std::string saved = save(m.booster, format);
    for (const auto& [setting, problem] : problems) {
      expect_damaged(with_setting(saved, setting, format == "json"), format,
                     problem);
    }
  }
}

TEST(XgbTreeCheckTest, NodeNumbersArePlacesInATree) {
  expect_problems(
      Model(kOneOutput),
      Problems{
          {{"left_children", 0, 0, 900},
           "tree 0: node 0 has child 900, but the "},
          {{"right_children", 1, 0, -1},
           "tree 1: node 0 has child -1, but the "},
          {{"right_children", 2, 0, -2147483648},
           "tree 2: node 0 has child -2147483648, but the tree has "},
          {{"parents", 3, 1, 900}, "tree 3: node 1 has parent 900, but the "},
          {{"parents", 0, 1, -1}, "tree 0: node 1 has parent -1, but the "},
          {{"parents", 0, 0, 0}, "tree 0: its root has parent 0"}});
}

TEST(XgbTreeCheckTest, EachNodeIsInOneBranch) {
  expect_problems(Model(kOneOutput),
                  Problems{{{"right_children", 0, 0, 1},
                            "tree 0: node 0 has child 1 twice"},
                           {{"left_children", 0, 0, 0},
                            "tree 0: node 0 has child 0, which has parent "},
                           {{"left_children", 1, 1, 0},
                            "tree 1: node 1 has child 0, which has parent "},
                           {{"left_children", 1, 1, 2},
                            "tree 1: node 1 has child 2, which has parent 0"},
                           {{"parents", 0, 2, 1},
                            "tree 0: node 0 has child 2, which has parent 1"},
                           {{"left_children", 0, 0, -1}, "tree 0: "}});
}

TEST(XgbTreeCheckTest, NodesOutsideTheBranchesAreCounted) {
  const Model m(kOneOutput);
  for (const auto& format : kFormats) {
    const std::string saved = changed(
        save(m.booster, format), {"left_children", 0, 0, -1}, format == "json");
    EXPECT_NE(load(saved, format).find(" nodes are in no branch"),
              std::string::npos);
  }
}

TEST(XgbTreeCheckTest, SplitsAreOnFeaturesOfTheTree) {
  expect_problems(
      Model(kOneOutput),
      Problems{
          {{"split_indices", 0, 0, 3},
           "tree 0: node 0 splits on feature 3, but the tree has 3 features"},
          {{"split_indices", 0, 0, -2}, "tree 0: node 0 splits on feature -2"},
          {{"split_indices", 0, 0, kPruned}, "tree 0: node 0 "},
          {{"default_left", 0, 0, 2}, "tree 0: node 0 has default_left 2"},
          {{"split_type", 0, 0, 1},
           "tree 0: split_type and categories_nodes differ on node 0"},
          {{"split_type", 0, 0, 2}, "tree 0: node 0 has split type 2"}});
}

TEST(XgbTreeCheckTest, PrunedNodesAreInNoBranch) {
  const Model pruned(
      Kind{"gbtree", 1, 4, {{"tree_method", "exact"}, {"gamma", "3"}}});
  const std::string whole = save(pruned.booster, "json");
  ASSERT_NE(whole.find("2147483647,"), std::string::npos);
  ASSERT_NE(whole.find(R"("num_deleted":"2")"), std::string::npos) << whole;
  expect_sound(pruned);

  const Model m(kOneOutput);
  for (const auto& format : kFormats) {
    const bool json = format == "json";
    const std::string saved = save(m.booster, format);
    const auto mark = [&](std::size_t node) {
      return changed(changed(saved, {"split_indices", 0, node, kPruned}, json),
                     {"default_left", 0, node, 1}, json);
    };
    expect_damaged(mark(0), format,
                   "tree 0: node 0 is deleted, but it has children");
    expect_damaged(mark(kLast), format,
                   "tree 0: it has 1 deleted nodes, not 0");
    expect_damaged(with_setting(mark(kLast), {"num_deleted", 0, "1"}, json),
                   format, "tree 0: node ");
  }
}

TEST(XgbTreeCheckTest, SettingsAgreeWithTheTrees) {
  expect_problems(
      Model(kOneOutput),
      SettingProblems{
          {{"num_nodes", 0, "0"}, "tree 0: it has 0 nodes"},
          {{"num_nodes", 1, "900"}, "tree 1: left_children has "},
          {{"num_nodes", 1, "3x"}, "tree 1: num_nodes is not a whole number"},
          {{"num_nodes", 1, "99999999999"},
           "tree 1: num_nodes is not a whole number"},
          {{"num_deleted", 0, "1"}, "tree 0: it has 0 deleted nodes, not 1"},
          {{"num_feature", 0, "9"},
           "tree 0 has 9 features, but the model has 3"},
          {{"num_feature", 0, "0"},
           "tree 0: node 0 splits on feature 0, but the tree has 0 features"},
          {{"num_feature", 4, "2"},
           "tree 0 has 3 features, but the model has 2"},
          {{"num_class", 0, "-1"}, "num_class is not a whole number"},
          {{"num_parallel_tree", 0, "0"}, "num_parallel_tree is 0"},
          {{"num_parallel_tree", 0, "3"},
           "it has 4 trees, but an iteration has 3"}});
}

TEST(XgbTreeCheckTest, TreesAreOfOutputsAndIterationsOfTheModel) {
  expect_problems(
      Model(kThreeOutputs),
      Problems{
          {{"tree_info", 0, 1, 3},
           "tree 1 is of output 3, but the model has 3"},
          {{"tree_info", 0, 5, -1},
           "tree 5 is of output -1, but the model has 3"},
          {{"iteration_indptr", 0, 0, 1},
           "iteration_indptr does not go up from 0 to the 6 trees"},
          {{"iteration_indptr", 0, 1, 900}, "iteration_indptr does not go up"},
          {{"iteration_indptr", 0, 2, 5}, "iteration_indptr does not go up"}});
}

TEST(XgbTreeCheckTest, VectorLeavesArePlacesInTheLeaves) {
  const Model m(kVectorLeaf);
  expect_sound(m);
  expect_problems(
      m,
      Problems{{{"right_children", 0, kLast, 900}, "tree 0: node "},
               {{"right_children", 0, kLast, -1}, "tree 0: node "},
               {{"left_children", 1, 0, 900}, "tree 1: node 0 has child 900"}});
  for (const auto& format : kFormats) {
    const std::string error =
        load(changed(save(m.booster, format), {"right_children", 0, kLast, 900},
                     format == "json"),
             format);
    EXPECT_NE(error.find(" is leaf 900, but the tree has "), std::string::npos)
        << error;
  }
  expect_problems(
      m, SettingProblems{
             {{"num_deleted", 0, "1"}, "tree 0: it has 0 deleted nodes, not 1"},
             {{"num_class", 0, "2"},
              "tree 0 has 3 outputs, but the model has 2"}});
  const std::string saved = save(m.booster, "json");
  const std::size_t at = places(saved, "leaf_weights", true).at(0);
  expect_damaged(std::string(saved).insert(at + 1, "1,"), "json",
                 "tree 0: leaf_weights has ");
  expect_damaged(std::string(saved).insert(at + 1, "\"a\","), "json",
                 "tree 0: leaf_weights is not a list of numbers");
  const std::size_t weights = places(saved, "base_weights", true).at(0);
  expect_damaged(std::string(saved).insert(weights + 1, "1,"), "json",
                 "tree 0: base_weights has ");
  for (const auto& format : kFormats) {
    for (const std::string field : {"split_type", "split_conditions"}) {
      expect_damaged(without_field(save(m.booster, format), field), format,
                     "tree 0: there is no " + field);
    }
  }
}

TEST(XgbTreeCheckTest, CategoriesAreOfCategoricalSplits) {
  const Categorical m;
  const std::string saved = save(m.booster, "json");
  ASSERT_FALSE(
      json_elements(saved, places(saved, "categories_nodes", true).at(0))
          .empty())
      << saved;
  expect_sound(m);
  expect_problems(
      m, Problems{{{"categories_nodes", 0, 0, 900}, "tree 0: split_type and "},
                  {{"split_type", 0, 0, 0},
                   "tree 0: split_type and categories_nodes differ on node 0"},
                  {{"categories_segments", 0, 0, 900}, "tree 0: node 0 has "},
                  {{"categories_segments", 0, 0, -1}, "tree 0: node 0 has "},
                  {{"categories_sizes", 0, 0, 0},
                   "tree 0: node 0 has 0 categories from 0, but the tree has "},
                  {{"categories_sizes", 0, 0, 900},
                   "tree 0: node 0 has 900 categories from 0, but the tree "},
                  {{"categories", 0, 0, -1}, "tree 0: it has category -1"},
                  {{"categories", 0, 0, 1 << 24},
                   "tree 0: it has category 16777216"}});
}

TEST(XgbTreeCheckTest, CategoricalSplitsAreNodesOfTheTree) {
  const Categorical m;
  std::string saved = save(m.booster, "json");
  const auto append = [&](const std::string& field, const std::string& number) {
    const std::size_t at = places(saved, field, true).at(0);
    const Element last = json_elements(saved, at).back();
    saved.insert(last.at + last.size, "," + number);
  };
  append("categories_nodes", "900");
  expect_damaged(
      saved, "json",
      "tree 0: the lists of its categorical splits differ in length");
  append("categories_segments", "0");
  append("categories_sizes", "1");
  expect_damaged(saved, "json",
                 "tree 0: categories_nodes has node 900 out of order, or it is "
                 "not in the tree");
}

TEST(XgbTreeCheckTest, FieldsThatXgboostReadsAreThere) {
  const Model m(kOneOutput);
  for (const auto& format : kFormats) {
    const std::string saved = save(m.booster, format);
    for (const std::string field :
         {"left_children", "right_children", "parents", "split_indices",
          "default_left", "split_conditions", "base_weights", "loss_changes",
          "sum_hessian", "categories_nodes"}) {
      expect_damaged(without_field(saved, field), format,
                     "tree 0: there is no " + field);
    }
  }
}

TEST(XgbTreeCheckTest, FieldsAreListsOfNumbersAsLongAsTheTree) {
  const Model m(kOneOutput);
  const std::string saved = save(m.booster, "json");
  for (const std::string field :
       {"left_children", "right_children", "parents", "split_indices",
        "default_left", "split_type", "split_conditions", "base_weights",
        "loss_changes", "sum_hessian"}) {
    const std::size_t at = places(saved, field, true).at(0);
    expect_damaged(std::string(saved).insert(at + 1, "0,"), "json",
                   "tree 0: " + field + " has ");
    expect_damaged(std::string(saved).insert(at + 1, "\"a\","), "json",
                   "tree 0: " + field + " is not a list of ");
    expect_damaged(std::string(saved).insert(at + 1, "[1],"), "json",
                   "tree 0: " + field + " is not a list of ");
    expect_damaged(std::string(saved).insert(at, "[1],\"" + field + "\":"),
                   "json", "tree 0: there are two values for " + field);
  }
  const std::size_t at = places(saved, "parents", true).at(0);
  for (const std::string number : {"1.5,", "99999999999999999999,", "null,"}) {
    expect_damaged(std::string(saved).insert(at + 1, number), "json",
                   "tree 0: parents is not a list of whole numbers");
  }
}

TEST(XgbTreeCheckTest, DropoutHasAWeightForEachTree) {
  const Model m(Kind{"dart", 1, 4, kDropTrees});
  expect_sound(m);
  const std::string saved = save(m.booster, "json");
  const std::size_t at = places(saved, "weight_drop", true).at(0);
  expect_damaged(std::string(saved).insert(at + 1, "1.0,"), "json",
                 "weight_drop has 5 values, but the model has 4 trees");
}

TEST(XgbTreeCheckTest, ALinearModelHasItsWeights) {
  const Model m(Kind{"gblinear", 3, 2, {}});
  expect_sound(m);
  for (const auto& format : kFormats) {
    const std::string saved = save(m.booster, format);
    expect_damaged(without_field(saved, "weights"), format,
                   "there is no weights");
    expect_damaged(
        with_setting(saved, {"num_feature", 0, "4"}, format == "json"), format,
        "weights has 12 values, but the model needs 15");
  }
}

TEST(XgbTreeCheckTest, AModelWithNoRoundsPasses) {
  for (const std::string booster : {"gbtree", "dart", "gblinear"}) {
    const Model m(Kind{booster, 3, 0, {}});
    ASSERT_EQ(xgb_booster_reset(m.booster), 0) << xgb_last_error();
    expect_sound(m);
  }
}

TEST(XgbTreeCheckTest, IterationsAreGivenOrNot) {
  const Model m(Kind{.rounds = 0});
  ASSERT_EQ(xgb_booster_reset(m.booster), 0) << xgb_last_error();
  std::string saved = save(m.booster, "json");
  EXPECT_EQ(load(without_field(saved, "iteration_indptr"), "json"), "");
  const std::size_t at = places(saved, "iteration_indptr", true).at(0);
  saved.replace(at, 3, "[]");
  expect_damaged(saved, "json", "iteration_indptr is empty");
}

// The model of an old dart booster is in its gbtree.
TEST(XgbTreeCheckTest, ABoosterHasOneModel) {
  const Model m(kOneOutput);
  std::string saved = save(m.booster, "json");
  saved.insert(saved.find("\"model\":"), "\"gbtree\":{\"model\":{}},");
  expect_damaged(saved, "json", "there are two values for model");
}

TEST(XgbTreeCheckTest, SoundModelsPass) {
  for (const std::string booster : {"gbtree", "dart"}) {
    for (const std::string method : {"hist", "approx", "exact"}) {
      for (const std::uint64_t outputs : std::vector<std::uint64_t>{1, 3}) {
        for (const Params& params : std::vector<Params>{
                 {},
                 {{"gamma", "1e9"}},
                 {{"num_parallel_tree", "3"}},
                 {{"grow_policy", "lossguide"}, {"max_leaves", "3"}},
                 {{"max_depth", "1"}}}) {
          Params all = params;
          all.emplace_back("tree_method", method);
          expect_sound(Model(Kind{booster, outputs, 3, all}));
        }
      }
    }
  }
}

TEST(XgbTreeCheckTest, AModelWithTreesOfBothKindsPasses) {
  const Model m(kThreeOutputs);
  m.set("multi_strategy", "multi_output_tree");
  ASSERT_EQ(xgb_booster_update_one_iter(m.booster, 2, m.dtrain), 0)
      << xgb_last_error();
  expect_sound(m);
  xgb_booster_t slice = xgb_booster_slice(m.booster, 1, 3, 1);
  for (const auto& format : kFormats)
    EXPECT_EQ(load(save(slice, format), format), "") << format;
  xgb_booster_free(slice);
}

// These wrote true and false, and had no categories, iterations or num_deleted.
TEST(XgbTreeCheckTest, FieldsOfOlderVersionsPass) {
  const Model m(kOneOutput);
  std::string saved = save(m.booster, "json");
  const std::size_t at = places(saved, "default_left", true).at(0);
  const Element flag = json_elements(saved, at).at(0);
  saved.replace(flag.at, flag.size, saved[flag.at] == '1' ? "true" : "false");
  EXPECT_EQ(load(saved, "json"), "");
  for (const std::string field : {"split_type", "iteration_indptr"})
    saved = without_field(saved, field);
  EXPECT_EQ(load(saved, "json"), "");
}

}  // namespace
