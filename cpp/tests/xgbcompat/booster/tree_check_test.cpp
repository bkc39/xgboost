#include <gtest/gtest.h>

#include <algorithm>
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

void expect_damaged(const std::string& saved, const std::string& format,
                    const std::string& problem) {
  const std::string error = load(saved, format);
  EXPECT_NE(error.find("invalid argument: the model is damaged: " + problem),
            std::string::npos)
      << format << ": " << error.substr(0, 300) << "\ninstead of " << problem;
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
           "iteration 0 has 1 trees, but num_parallel_tree is 3"}});
  for (const auto& format : kFormats) {
    const std::string saved = without_field(
        save(Model(kOneOutput).booster, format), "iteration_indptr");
    expect_damaged(
        with_setting(saved, {"num_parallel_tree", 0, "3"}, format == "json"),
        format, "it has 4 trees, but num_parallel_tree is 3");
  }
}

// A list of numbers has the node or leaf 0, so `count` is the first without.
TEST(XgbTreeCheckTest, TheFirstNumberPastTheEndIsNoPlace) {
  const auto count = [](const std::string& saved, const std::string& field,
                        bool json) {
    return static_cast<std::int64_t>(
        elements(saved, places(saved, field, json).at(0), json).size());
  };
  const Model scalar(kOneOutput);
  const Model vector(kVectorLeaf);
  for (const auto& format : kFormats) {
    const bool json = format == "json";
    const std::string saved = save(scalar.booster, format);
    const std::int64_t nodes = count(saved, "parents", json);
    expect_damaged(changed(saved, {"right_children", 0, 0, nodes}, json),
                   format,
                   "tree 0: node 0 has child " + std::to_string(nodes) +
                       ", but the tree has " + std::to_string(nodes));
    const std::string leaves = save(vector.booster, format);
    const std::int64_t leaf = count(leaves, "leaf_weights", json) / 3;
    EXPECT_EQ(
        load(changed(leaves, {"right_children", 0, kLast, leaf - 1}, json),
             format),
        "");
    const std::string error =
        load(changed(leaves, {"right_children", 0, kLast, leaf}, json), format);
    EXPECT_NE(error.find(" is leaf " + std::to_string(leaf) +
                         ", but the tree has " + std::to_string(leaf)),
              std::string::npos)
        << error;
  }
}

// XGBoost reads a setting from a stream.
TEST(XgbTreeCheckTest, SettingsMayHaveSpacesAndAPlusSign) {
  const Model m(kThreeOutputs);
  for (const auto& format : kFormats) {
    const bool json = format == "json";
    const std::string saved = save(m.booster, format);
    const std::string nodes = std::to_string(
        elements(saved, places(saved, "parents", json).at(0), json).size());
    for (const auto& [before, after] :
         std::vector<std::pair<std::string, std::string>>{
             {" ", ""}, {"+", ""}, {"", " "}, {" \t+", " "}}) {
      if (json && before.size() > 1)
        continue;
      for (const Setting& setting :
           {Setting{"num_nodes", 0, nodes}, Setting{"num_feature", 0, "3"},
            Setting{"num_feature", 6, "3"}, Setting{"num_class", 0, "3"},
            Setting{"num_target", 0, "1"}, Setting{"num_deleted", 0, "0"}}) {
        EXPECT_EQ(load(with_setting(saved,
                                    {setting.field, setting.place,
                                     before + setting.value + after},
                                    json),
                       format),
                  "")
            << format << " " << setting.field << " " << before << after;
      }
    }
    for (const std::string number : {"", " ", "+", "+-3", "3x", "3 3"}) {
      expect_damaged(with_setting(saved, {"num_nodes", 0, number}, json),
                     format, "tree 0: num_nodes is not a whole number");
    }
  }
}

TEST(XgbTreeCheckTest, AModelMayHaveMoreFeaturesThanATreeCanSplitOn) {
  const Model m(kOneOutput);
  const Model linear(Kind{"gblinear", 3, 2, {}});
  for (const auto& format : kFormats) {
    const bool json = format == "json";
    const std::string saved = save(m.booster, format);
    EXPECT_EQ(load(with_setting(saved, {"num_feature", 4, "4294967295"}, json),
                   format),
              "");
    expect_damaged(with_setting(saved, {"num_feature", 4, "4294967296"}, json),
                   format, "num_feature is not a whole number");
    expect_damaged(with_setting(save(linear.booster, format),
                                {"num_feature", 0, "4294967295"}, json),
                   format,
                   "weights has 12 values, but the model needs 12884901888");
  }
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

// XGBoost takes them from the booster, where older versions had them.
TEST(XgbTreeCheckTest, DropoutWeightsAreCheckedInBothPlaces) {
  const Model m(Kind{"dart", 1, 4, kDropTrees});
  const std::string saved = save(m.booster, "json");
  const auto with_weights = [&](const std::string& in_model,
                                const std::string& in_booster, bool first) {
    std::string changed = saved;
    const std::size_t at = places(changed, "weight_drop", true).at(0);
    changed.replace(at, changed.find(']', at) + 1 - at, in_model);
    const std::string name = R"("name":"gbtree")";
    const std::size_t model = changed.find("\"model\":");
    const std::size_t place = first ? model : changed.find(name, model);
    return changed.insert(place, "\"weight_drop\":" + in_booster + ",");
  };
  const std::string right = "[1.0,1.0,1.0,1.0]";
  for (const bool first : {true, false}) {
    EXPECT_EQ(load(with_weights(right, right, first), "json"), "");
    const std::string problem =
        "weight_drop has 1 values, but the model has 4 trees";
    expect_damaged(with_weights(right, "[1.0]", first), "json", problem);
    expect_damaged(with_weights("[1.0]", right, first), "json", problem);
  }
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

TEST(XgbTreeCheckTest, IterationsAreGivenOrNot) {
  const Model trained(kOneOutput);
  EXPECT_EQ(
      load(without_field(save(trained.booster, "json"), "iteration_indptr"),
           "json"),
      "");
  const Model m(Kind{.rounds = 0});
  ASSERT_EQ(xgb_booster_reset(m.booster), 0) << xgb_last_error();
  std::string saved = save(m.booster, "json");
  expect_damaged(without_field(saved, "iteration_indptr"), "json",
                 "there is no iteration_indptr, and it has no trees");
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

}  // namespace
