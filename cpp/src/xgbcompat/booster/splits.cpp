#include <xgboost/c_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "xgbcompat/detail/error.hpp"
#include "xgbcompat/detail/handles.hpp"
#include "xgbcompat/detail/model_input.hpp"
#include "xgbcompat/detail/model_reader.hpp"
#include "xgbcompat/xgbcompat.hpp"

namespace {

using xgbcompat::check;
using xgbcompat::detail::Input;
using xgbcompat::detail::JsonReader;
using xgbcompat::detail::UbjReader;

[[noreturn]] void fail(const std::string& problem) {
  xgbcompat::g_last_error = "xgb_booster_find_split_in_bin: " + problem;
  throw std::runtime_error(xgbcompat::g_last_error);
}

struct Split {
  std::size_t tree;
  int kind;
  std::uint64_t feature;
  float value;
};

// The array that an array interface describes.  It is XGBoost's own.
template <typename T>
std::span<const T> array_of(std::string_view interface) {
  std::vector<std::int64_t> data;
  std::vector<std::int64_t> shape;
  JsonReader in{Input{interface}};
  in.each_member([&](std::string_view key) {
    if (key == "data") {
      in.integers(data);
    } else if (key == "shape") {
      in.integers(shape);
    } else {
      in.skip();
    }
  });
  if (data.empty() || shape.size() != 1)
    fail("cannot read the bins");
  return {reinterpret_cast<const T*>(static_cast<std::uintptr_t>(data.front())),
          static_cast<std::size_t>(shape.front())};
}

// The edges of the bins of each feature, from below.  Those of numbers begin
// with -infinity.  Valid until the next call that asks for them.
class Bins {
 public:
  explicit Bins(DMatrixHandle matrix) {
    const char* starts = nullptr;
    const char* edges = nullptr;
    check(XGDMatrixGetQuantileCut(matrix, "{}", &starts, &edges),
          "XGDMatrixGetQuantileCut");
    starts_ = array_of<std::uint64_t>(starts);
    edges_ = array_of<float>(edges);
  }

  // A feature that the DMatrix does not have is missing in every row.  A
  // category has a bin of its own, so any split sends all of it one way.
  [[nodiscard]] int kind_of_split_in_bin(std::uint64_t feature, float value,
                                         bool by_categories) const {
    if (feature + 1 >= starts_.size())
      return XGB_SPLIT_NONE;
    const auto edges = edges_.subspan(starts_[feature],
                                      starts_[feature + 1] - starts_[feature]);
    if (edges.empty() ||
        edges.front() != -std::numeric_limits<float>::infinity())
      return XGB_SPLIT_NONE;
    if (by_categories)
      return XGB_SPLIT_OF_CATEGORIES;
    return std::ranges::binary_search(edges, value) ? XGB_SPLIT_NONE
                                                    : XGB_SPLIT_OF_NUMBERS;
  }

 private:
  std::span<const std::uint64_t> starts_;
  std::span<const float> edges_;
};

// Reads the trees of a model that XGBoost has just saved.
class SplitSearch {
 public:
  SplitSearch(std::string_view model, const Bins& bins)
      : in_(Input{model}), bins_(bins) {
    member("learner", [this] {
      member("gradient_booster",
             [this] { member("model", [this] { forest(); }); });
    });
  }

  [[nodiscard]] std::optional<Split> first(std::uint64_t begin,
                                           std::uint64_t end) const {
    const std::size_t from = first_tree(begin);
    const std::size_t to = first_tree(end == 0 ? ends_.size() : end);
    const auto found = std::ranges::find_if(found_, [&](const Split& split) {
      return from <= split.tree && split.tree < to;
    });
    return found == found_.end() ? std::nullopt : std::optional(*found);
  }

 private:
  struct Nodes {
    std::vector<std::int64_t> left, feature, type;
    std::vector<float> value;
  };

  [[nodiscard]] std::size_t first_tree(std::uint64_t round) const {
    return round < ends_.size() ? static_cast<std::size_t>(ends_[round])
                                : trees_;
  }

  template <typename F>
  void member(std::string_view name, F read_value) {
    in_.each_member([&](std::string_view key) {
      if (key == name) {
        read_value();
      } else {
        in_.skip();
      }
    });
  }

  void forest() {
    in_.each_member([this](std::string_view key) {
      if (key == "trees") {
        in_.each_element([this] { tree(); });
      } else if (key == "iteration_indptr") {
        in_.integers(ends_);
      } else {
        in_.skip();
      }
    });
  }

  void tree() {
    Nodes nodes;
    bool whole = true;
    in_.each_member([&](std::string_view key) {
      if (key == "left_children") {
        whole = in_.integers(nodes.left) && whole;
      } else if (key == "split_indices") {
        whole = in_.integers(nodes.feature) && whole;
      } else if (key == "split_type") {
        whole = in_.integers(nodes.type) && whole;
      } else if (key == "split_conditions") {
        whole = in_.floats(nodes.value) && whole;
      } else {
        in_.skip();
      }
    });
    const std::size_t size = nodes.left.size();
    if (!whole || size == 0 || nodes.feature.size() != size ||
        nodes.type.size() != size || nodes.value.size() != size)
      fail("cannot read tree " + std::to_string(trees_));
    search(nodes);
    ++trees_;
  }

  // A leaf has no left child, and neither has a node that XGBoost has pruned.
  void search(const Nodes& nodes) {
    for (std::size_t node = 0; node < nodes.left.size(); ++node) {
      if (nodes.left[node] < 0)
        continue;
      const auto feature = static_cast<std::uint64_t>(nodes.feature[node]);
      const int kind = bins_.kind_of_split_in_bin(feature, nodes.value[node],
                                                  nodes.type[node] == 1);
      if (kind != XGB_SPLIT_NONE) {
        found_.push_back({trees_, kind, feature, nodes.value[node]});
        return;
      }
    }
  }

  UbjReader in_;
  const Bins& bins_;
  std::size_t trees_ = 0;
  // Where the trees of each round begin, and the number of trees.
  std::vector<std::int64_t> ends_;
  // The first of each tree that has one.
  std::vector<Split> found_;
};

}  // namespace

extern "C" {

int xgb_booster_find_split_in_bin(xgb_booster_t handle,
                                  uint64_t iteration_begin,
                                  uint64_t iteration_end, xgb_dmatrix_t dmat,
                                  int* out_kind, uint64_t* out_feature,
                                  float* out_value) {
  if (!handle || !dmat || !out_kind || !out_feature || !out_value) {
    xgbcompat::g_last_error = "xgb_booster_find_split_in_bin: invalid argument";
    return 1;
  }
  *out_kind = XGB_SPLIT_NONE;
  *out_feature = 0;
  *out_value = 0.0f;
  try {
    bst_ulong size = 0;
    const char* model = nullptr;
    check(XGBoosterSaveModelToBuffer(static_cast<BoosterHandle>(handle),
                                     R"({"format":"ubj"})", &size, &model),
          "XGBoosterSaveModelToBuffer");
    const Bins bins{static_cast<DMatrixHandle>(dmat)};
    const auto split =
        SplitSearch{{model, static_cast<std::size_t>(size)}, bins}.first(
            iteration_begin, iteration_end);
    if (split) {
      *out_kind = split->kind;
      *out_feature = split->feature;
      *out_value = split->value;
    }
    return 0;
  } catch (const xgbcompat::detail::Unreadable&) {
    xgbcompat::g_last_error =
        "xgb_booster_find_split_in_bin: cannot read the model";
    return 1;
  } catch (const std::exception& e) {
    xgbcompat::g_last_error = e.what();
    return 1;
  } catch (...) {
    xgbcompat::g_last_error =
        "xgb_booster_find_split_in_bin: unknown exception";
    return 1;
  }
}

}  // extern "C"
