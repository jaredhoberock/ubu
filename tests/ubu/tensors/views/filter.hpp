#include <cassert>
#include <concepts>
#include <span>
#include <string>
#include <ubu/ubu.hpp>
#include <utility>
#include <vector>

namespace ns
{

// a function which counts its calls
struct counted_identity
{
  int* num_calls;

  constexpr int operator()(int x) const
  {
    ++*num_calls;
    return x;
  }
};

// a predicate which counts its calls
struct counted_is_odd
{
  int* num_calls;

  constexpr bool operator()(int x) const
  {
    ++*num_calls;
    return x % 2 == 1;
  }
};

template<class T, class P>
concept has_filter = requires(T tensor, P pred)
{
  ubu::filter(tensor, pred);
};

} // end ns

void test_filter()
{
  using namespace ubu;

  // the elements are not their positions, so a view of positions is caught
  std::vector<int> numbers = {10, 11, 12, 13, 14, 15};

  auto is_odd = [](int x)
  {
    return x % 2 == 1;
  };

  // a predicate is required to be callable with an element
  static_assert(ns::has_filter<std::span<int>, bool (*)(int)>);
  static_assert(not ns::has_filter<std::span<int>, bool (*)(std::string)>);

  {
    // test a vector

    std::span vector(numbers.data(), numbers.size());

    auto result = filter(vector, is_odd);

    static_assert(view<decltype(result)>);

    // the view has the vector's shape, and the elements which satisfy the predicate at their positions
    assert(6 == shape(result));

    for(int i = 0; i < 6; ++i)
    {
      assert((i % 2 == 1) == element_exists(result, i));
    }

    assert(11 == result[1]);
    assert(13 == result[3]);
    assert(15 == result[5]);
  }

  {
    // test that the view does not claim a size, and that a loop over it visits only its elements

    std::span vector(numbers.data(), numbers.size());

    auto result = filter(vector, is_odd);

    static_assert(not sized_vector_like<decltype(result)>);

    std::vector<int> visited;
    for(int x : result)
    {
      visited.push_back(x);
    }

    assert(std::vector<int>({11, 13, 15}) == visited);
  }

  {
    // test a predicate which every element satisfies, and one which none does

    std::span vector(numbers.data(), numbers.size());

    auto all_of_it = filter(vector, [](int)
    {
      return true;
    });

    auto none_of_it = filter(vector, [](int)
    {
      return false;
    });

    for(int i = 0; i < 6; ++i)
    {
      assert(element_exists(all_of_it, i));
      assert(10 + i == all_of_it[i]);

      assert(not element_exists(none_of_it, i));
    }
  }

  {
    // test assignment through the view

    std::vector<int> copy = numbers;

    auto result = filter(std::span(copy.data(), copy.size()), is_odd);

    // an element of the view is the vector's element
    static_assert(std::same_as<int&, decltype(result[1])>);

    result[1] = -1;
    result[3] = -1;
    result[5] = -1;

    assert(std::vector<int>({10, -1, 12, -1, 14, -1}) == copy);
  }

  {
    // test a vector whose elements are computed by a function

    int num_calls = 0;

    std::span vector(numbers.data(), numbers.size());

    auto result = filter(transform(vector, ns::counted_identity{&num_calls}), is_odd);

    // an element is a value, not a reference to a temporary
    static_assert(std::same_as<int, decltype(result[1])>);

    // asking whether an element exists computes it, because the predicate is asked of it
    assert(element_exists(result, 1));
    assert(1 == num_calls);

    // reading an element computes it again
    assert(11 == result[1]);
    assert(2 == num_calls);
  }

  {
    // test a vector with holes

    int num_calls = 0;

    std::span vector(numbers.data(), numbers.size());

    auto result = filter(hide(vector, true), ns::counted_is_odd{&num_calls});

    // the predicate is not asked of an element which does not exist
    for(int i = 0; i < 6; ++i)
    {
      assert(not element_exists(result, i));
    }

    assert(0 == num_calls);
  }

  {
    // test a vector which has fewer elements than its shape

    // a window of shape 4 of a span of 3 elements
    auto vector = trim(std::span(numbers.data(), 3), 4_c);

    auto result = filter(vector, is_odd);

    assert(4 == shape(result));

    assert(not element_exists(result, 0));
    assert(element_exists(result, 1));
    assert(not element_exists(result, 2));

    // an element which the vector does not have does not exist
    assert(not element_exists(result, 3));

    assert(11 == result[1]);
  }

  {
    // test a view of a view

    std::span vector(numbers.data(), numbers.size());

    auto result = filter(filter(vector, is_odd), [](int x)
    {
      return 12 < x;
    });

    // an element exists when it satisfies both predicates
    for(int i = 0; i < 6; ++i)
    {
      assert((i == 3 or i == 5) == element_exists(result, i));
    }

    assert(13 == result[3]);
    assert(15 == result[5]);
  }

  {
    // test a matrix

    std::span vector(numbers.data(), numbers.size());

    // 2 rows and 3 columns
    auto matrix = reshape(vector, ubu::int2(2,3));

    auto result = filter(matrix, is_odd);

    assert(ubu::int2(2,3) == shape(result));

    for(auto coord : lattice(ubu::int2(2,3)))
    {
      int expected = 10 + coord.x + 2 * coord.y;

      assert((expected % 2 == 1) == element_exists(result, coord));

      if(expected % 2 == 1)
      {
        assert(expected == result[coord]);
      }
    }

    // a column of the view has the elements of the matrix's column which satisfy the predicate
    auto column_1 = slice(result, std::pair(_, 1));

    assert(2 == shape(column_1));

    assert(not element_exists(column_1, 0));
    assert(element_exists(column_1, 1));
    assert(13 == column_1[1]);
  }

  {
    // test windows of the view

    std::span vector(numbers.data(), numbers.size());

    auto filtered = filter(vector, is_odd);

    auto cropped = crop(filtered, 2, 4_c);
    auto trimmed = trim(filtered, 4_c);

    assert(4 == shape(cropped));
    assert(4 == shape(trimmed));

    // the elements of each window are the view's
    assert(not element_exists(cropped, 0));
    assert(element_exists(cropped, 1));
    assert(not element_exists(cropped, 2));
    assert(element_exists(cropped, 3));
    assert(13 == cropped[1]);
    assert(15 == cropped[3]);

    assert(not element_exists(trimmed, 0));
    assert(element_exists(trimmed, 1));
    assert(not element_exists(trimmed, 2));
    assert(element_exists(trimmed, 3));
    assert(11 == trimmed[1]);
    assert(13 == trimmed[3]);

    // the window which begins at position 3
    auto dropped = drop(filtered, 3);

    assert(3 == shape(dropped));

    assert(element_exists(dropped, 0));
    assert(not element_exists(dropped, 1));
    assert(element_exists(dropped, 2));
    assert(13 == dropped[0]);
    assert(15 == dropped[2]);
  }
}
