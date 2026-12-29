#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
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

TEST(XgbOldTreesTest, MultiOutputTreesWithoutAFieldAreRefused) {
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

TEST(XgbOldTreesTest, FilesAreRefusedWhateverTheirNames) {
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

TEST(XgbOldTreesTest, TreesInsideAnOldDartBoosterAreFound) {
  EXPECT_TRUE(is_refusal(
      load(R"({"learner":{"gradient_booster":{"gbtree":{"model":{"trees":[)"
           R"({"tree_param":{"size_leaf_vector":"3"}}]}},"name":"dart"}}})",
           "json")));
}

TEST(XgbOldTreesTest, SpacesInJsonHideNothing) {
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

TEST(XgbOldTreesTest, WordsInNamesAndAttributesAreNotFields) {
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

TEST(XgbOldTreesTest, WhatIsCutOffIsLeftToXgboost) {
  const Model m(Kind{"gbtree", 1, 1});
  const std::string saved = save(m.booster, "json");
  for (std::size_t size = 1; size < saved.size(); size += 7) {
    const std::string error = load(saved.substr(0, size), "json");
    EXPECT_FALSE(error.empty()) << size;
    EXPECT_FALSE(is_refusal(error)) << size;
  }
}

}  // namespace
