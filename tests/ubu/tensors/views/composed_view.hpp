#include <algorithm>
#include <cassert>
#include <numeric>
#include <ranges>
#include <span>
#include <ubu/tensors/coordinates/comparisons.hpp>
#include <ubu/tensors/iterators.hpp>
#include <ubu/tensors/matrices/column_major_layout.hpp>
#include <ubu/tensors/shapes/convert_shape.hpp>
#include <ubu/tensors/shapes/shape_size.hpp>
#include <ubu/tensors/views/composed_view.hpp>
#include <ubu/tensors/views/domain.hpp>
#include <ubu/tensors/views/lattice.hpp>
#include <ubu/tensors/views/layouts/compact_left_major_layout.hpp>
#include <ubu/tensors/views/layouts/compact_right_major_layout.hpp>
#include <ubu/tensors/views/slices/slice.hpp>
#include <fmt/core.h>
#include <fmt/ranges.h>

namespace ns = ubu;

template<ns::coordinate S>
void test(S shape)
{
  using namespace ns;

  {
    // left-major view of a lattice

    lattice tensor(shape);
    compact_left_major_layout layout(shape);

    composed_view v(tensor, layout);

    for(auto c : domain(v))
    {
      auto result = v[c];
      auto expected = tensor[c];
      assert(expected == result);
    }

    assert(std::ranges::is_sorted(domain(v), ns::colex_less));
  }

  {
    // right-major view of a lattice

    lattice tensor(shape);
    compact_right_major_layout layout(shape);

    composed_view v(tensor, layout);

    for(auto c : domain(v))
    {
      auto result = v[c];
      auto expected = tensor[ns::apply_stride(ns::compact_right_major_stride(shape), c)];
      assert(expected == result);
    }
  }
}

void test_slice()
{
  using namespace ns;
  using namespace std;

  ns::int2 shape(3,3);
  vector<int> tensor(shape_size(shape));
  iota(tensor.begin(), tensor.end(), 0);

  {
    // test slice of a composed_view<T*,...>
    composed_view A(tensor.data(), column_major_layout(shape));

    // A is
    // +---+---+---+
    // | 0 | 3 | 6 |
    // +---+---+---+
    // | 1 | 4 | 7 |
    // +---+---+---+
    // | 2 | 5 | 8 |
    // +---+---+---+

    array<int,3> expected{{3,4,5}};

    auto column_1 = slice(A, pair(_,1));

    static_assert(std::same_as<decltype(column_1), composed_view<int*, strided_layout<int, constant<1>>>>);

    assert(ranges::equal(expected, column_1));
  }

  {
    // test slice of a composed_view<std::span<T>, ...>
    composed_view A(span(tensor.data(), tensor.size()), column_major_layout(shape));

    // A is
    // +---+---+---+
    // | 0 | 3 | 6 |
    // +---+---+---+
    // | 1 | 4 | 7 |
    // +---+---+---+
    // | 2 | 5 | 8 |
    // +---+---+---+

    array<int,3> expected{{3,4,5}};

    auto column_1 = slice(A, pair(_,1));

    static_assert(std::same_as<decltype(column_1), composed_view<span<int>, strided_layout<int, constant<1>>>>);

    assert(ranges::equal(expected, column_1));
  }
}

// a function which doubles its argument, and has a result only for an even argument
struct double_of_even
{
  constexpr int operator()(int x) const
  {
    return 2 * x;
  }

  constexpr bool element_exists(int x) const
  {
    return x % 2 == 0;
  }
};

void test_function()
{
  using namespace ns;
  using namespace std;

  vector<int> numbers = {10, 11, 12, 13};

  span tensor(numbers.data(), numbers.size());

  {
    // test a function without its own element_exists

    composed_view v([](int x)
    {
      return 2 * x;
    },
    tensor);

    // the function has a result for every element of the tensor, so the view has the tensor's size
    static_assert(sized_tensor<decltype(v)>);
    assert(4 == v.size());

    for(int i = 0; i < 4; ++i)
    {
      assert(ns::element_exists(v, i));
      assert(2 * numbers[i] == v[i]);
    }
  }

  {
    // test a function with its own element_exists

    composed_view v(double_of_even{}, tensor);

    // the view has holes, so it has no size
    static_assert(not sized_tensor<decltype(v)>);

    // an element exists when the function has a result for the tensor's element
    assert(ns::element_exists(v, 0));
    assert(not ns::element_exists(v, 1));
    assert(ns::element_exists(v, 2));
    assert(not ns::element_exists(v, 3));

    assert(20 == v[0]);
    assert(24 == v[2]);
  }
}

void test_composed_view()
{
  using namespace std;

  size_t n = 12345;

  test(n);
  test(ns::convert_shape<ns::int2>(n));
  test(ns::convert_shape<ns::int3>(n));
  test(ns::convert_shape<pair<int, ns::int2>>(n));
  test(ns::convert_shape<pair<ns::int3, ns::int2>>(n));

  test_slice();

  test_function();
}

