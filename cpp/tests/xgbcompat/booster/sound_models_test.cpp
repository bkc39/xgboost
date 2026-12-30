// The check must take every model that XGBoost made.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "xgbcompat/support/models.hpp"
#include "xgbcompat/support/saved_models.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace {

using namespace xgbcompat_test_support;

TEST(XgbSoundModelsTest, AModelOfAnySettingsPasses) {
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

// The counts of trees in iteration_indptr are of 16 bits from 127 on.
TEST(XgbSoundModelsTest, AModelWithManyRoundsPasses) {
  const Model m(Kind{"gbtree", 1, 300, {}});
  const std::string saved = save(m.booster, "ubj");
  const std::size_t at = places(saved, "iteration_indptr", false).at(0);
  ASSERT_EQ(saved[ubjson_elements(saved, at).at(130).at - 1], 'I');
  expect_sound(m);
}

TEST(XgbSoundModelsTest, AModelWithManyTargetsPasses) {
  const Model m(Kind{"gbtree", 1, 0, {{"num_target", "3"}}});
  const std::vector<float> ones(m.fixture.nrow * 3, 1.0f);
  ASSERT_EQ(xgb_booster_train_one_iter(m.booster, m.dtrain, 0, ones.data(),
                                       ones.data(), m.fixture.nrow, 3),
            0)
      << xgb_last_error();
  const std::string saved = save(m.booster, "json");
  EXPECT_NE(saved.find(R"("tree_info":[0,1,2])"), std::string::npos);
  EXPECT_NE(saved.find(R"("num_class":"0")"), std::string::npos);
  expect_sound(m);
}

// Its inner nodes have a weight for each projected gradient.
TEST(XgbSoundModelsTest, AModelWithProjectedGradientsPasses) {
  Params params = kVectorLeaf.params;
  params.emplace_back("multi_projection_ratio", "0.5");
  const Model m(Kind{"gbtree", 6, 2, params});
  const std::string saved = save(m.booster, "json");
  const auto count = [&](const std::string& field) {
    return json_elements(saved, places(saved, field, true).at(0)).size();
  };
  ASSERT_EQ(count("base_weights"), 3 * count("parents"));
  expect_sound(m);
}

TEST(XgbSoundModelsTest, AModelWithTreesOfBothKindsPasses) {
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
TEST(XgbSoundModelsTest, FieldsOfOlderVersionsPass) {
  const Model m(kOneOutput);
  std::string saved = save(m.booster, "json");
  // The words are longer than the numbers, so the last is the first to change.
  auto fields = places(saved, "default_left", true);
  std::ranges::reverse(fields);
  for (const std::size_t at : fields) {
    auto flags = json_elements(saved, at);
    std::ranges::reverse(flags);
    for (const Element flag : flags) {
      saved.replace(flag.at, flag.size,
                    saved[flag.at] == '1' ? "true" : "false");
    }
  }
  EXPECT_EQ(load(saved, "json"), "");
  for (const std::string field :
       {"split_type", "categories", "iteration_indptr", "num_deleted"}) {
    ASSERT_NE(saved.find(field), std::string::npos) << field;
    saved = without_field(saved, field);
    EXPECT_EQ(saved.find(field), std::string::npos) << field;
  }
  EXPECT_EQ(load(saved, "json"), "");
}

TEST(XgbSoundModelsTest, AModelWithNoRoundsPasses) {
  for (const std::string booster : {"gbtree", "dart", "gblinear"}) {
    const Model m(Kind{booster, 3, 0, {}});
    ASSERT_EQ(xgb_booster_reset(m.booster), 0) << xgb_last_error();
    expect_sound(m);
  }
}

}  // namespace
