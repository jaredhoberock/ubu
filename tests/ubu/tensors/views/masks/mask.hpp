#include <array>
#include <cassert>
#include <concepts>
#include <span>
#include <ubu/ubu.hpp>
#include <utility>
#include <vector>

namespace ns
{

// a function of a coordinate which is true where it has a flag, and has no flag at coordinates 2 and 3
struct flags_with_holes
{
  constexpr bool operator()(int) const
  {
    return true;
  }

  constexpr bool element_exists(int i) const
  {
    return i != 2 and i != 3;
  }
};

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

} // end ns

void test_mask()
{
  using namespace ubu;

  std::vector<int> numbers = {0, 1, 2, 3, 4, 5};

  {
    // test a vector and a vector of flags

    std::span vector(numbers.data(), numbers.size());

    std::array<bool,6> flags = {true, false, true, true, false, false};

    auto result = mask(vector, std::span(flags.data(), flags.size()));

    static_assert(view<decltype(result)>);

    assert(6 == shape(result));

    for(int i = 0; i < 6; ++i)
    {
      assert(flags[i] == element_exists(result, i));

      if(flags[i])
      {
        // an element is at the coordinate it has in the vector
        assert(i == result[i]);
      }
    }
  }

  {
    // test flags which are a view of the vector's elements

    std::span vector(numbers.data(), numbers.size());

    auto result = mask(vector, transform(vector, [](int x)
    {
      return x % 3 == 0;
    }));

    assert(6 == shape(result));

    assert(element_exists(result, 0));
    assert(not element_exists(result, 1));
    assert(not element_exists(result, 2));
    assert(element_exists(result, 3));
    assert(not element_exists(result, 4));
    assert(not element_exists(result, 5));

    assert(0 == result[0]);
    assert(3 == result[3]);
  }

  {
    // test flags which are a function of a coordinate

    std::span vector(numbers.data(), numbers.size());

    auto result = mask(vector, [](int i)
    {
      return i >= 4;
    });

    assert(6 == shape(result));

    for(int i = 0; i < 6; ++i)
    {
      assert((i >= 4) == element_exists(result, i));
    }

    assert(4 == result[4]);
    assert(5 == result[5]);
  }

  {
    // test a matrix and a matrix of flags

    std::span vector(numbers.data(), numbers.size());

    // 2 rows and 3 columns
    auto matrix = reshape(vector, ubu::int2(2,3));

    // the elements of row 1
    auto result = mask(matrix, transform(matrix, [](int x)
    {
      return x % 2 == 1;
    }));

    assert(ubu::int2(2,3) == shape(result));

    for(auto coord : lattice(ubu::int2(2,3)))
    {
      assert((coord.x == 1) == element_exists(result, coord));

      if(coord.x == 1)
      {
        assert(coord.x + 2 * coord.y == result[coord]);
      }
    }
  }

  {
    // test a vector which has fewer elements than its shape

    // a window of shape 4 of a span of 3 elements
    auto vector = trim(std::span(numbers.data(), 3), 4_c);

    std::array<bool,4> flags = {true, false, true, true};

    auto result = mask(vector, std::span(flags.data(), flags.size()));

    assert(4 == shape(result));

    assert(element_exists(result, 0));
    assert(not element_exists(result, 1));
    assert(element_exists(result, 2));

    // an element which the vector does not have does not exist, whatever its flag
    assert(not element_exists(result, 3));
  }

  {
    // test flags which have fewer elements than their shape

    std::span vector(numbers.data(), 4);

    std::array<bool,4> flags = {true, false, true, true};

    // a window of shape 4 of a span of 2 flags
    auto result = mask(vector, trim(std::span(flags.data(), 2), 4_c));

    assert(4 == shape(result));

    assert(element_exists(result, 0));
    assert(not element_exists(result, 1));

    // an element whose flag does not exist does not exist
    assert(not element_exists(result, 2));
    assert(not element_exists(result, 3));
  }

  {
    // test assignment through the view

    std::vector<int> copy = numbers;

    std::array<bool,6> flags = {true, false, true, true, false, false};

    auto result = mask(std::span(copy.data(), copy.size()), std::span(flags.data(), flags.size()));

    for(int i = 0; i < 6; ++i)
    {
      if(element_exists(result, i))
      {
        result[i] = -1;
      }
    }

    assert(std::vector<int>({-1, 1, -1, -1, 4, 5}) == copy);
  }

  {
    // test flags which are a function without a flag at some coordinates

    std::span vector(numbers.data(), numbers.size());

    auto result = mask(vector, ns::flags_with_holes{});

    // an element whose flag does not exist does not exist
    for(int i = 0; i < 6; ++i)
    {
      assert((i != 2 and i != 3) == element_exists(result, i));
    }
  }

  {
    // test that a mask of a span does not claim a size, and that a loop over it visits only its elements

    std::span vector(numbers.data(), numbers.size());

    std::array<bool,6> flags = {true, false, true, true, false, false};

    auto result = mask(vector, std::span(flags.data(), flags.size()));

    static_assert(not sized_vector_like<decltype(result)>);

    std::vector<int> visited;
    for(int x : result)
    {
      visited.push_back(x);
    }

    assert(std::vector<int>({0, 2, 3}) == visited);
  }

  {
    // test a vector whose elements are computed by a function

    int num_calls = 0;

    std::span vector(numbers.data(), numbers.size());

    std::array<bool,6> flags = {true, false, true, true, false, false};

    auto result = mask(transform(vector, ns::counted_identity{&num_calls}), std::span(flags.data(), flags.size()));

    // an element is a value, not a reference to a temporary
    static_assert(std::same_as<int, decltype(result[0])>);

    // asking whether an element exists does not compute it
    int num_elements = 0;
    for(int i = 0; i < 6; ++i)
    {
      num_elements += element_exists(result, i);
    }

    assert(3 == num_elements);
    assert(0 == num_calls);

    // reading an element computes it once
    assert(2 == result[2]);
    assert(1 == num_calls);
  }

  {
    // test windows of the view

    std::span vector(numbers.data(), numbers.size());

    std::array<bool,6> flags = {true, false, true, true, false, false};

    auto masked = mask(vector, std::span(flags.data(), flags.size()));

    // a window keeps its constant shape
    auto cropped = crop(masked, 2, 4_c);
    auto trimmed = trim(masked, 4_c);

    static_assert(constant_shaped<decltype(cropped)>);
    static_assert(constant_shaped<decltype(trimmed)>);

    assert(4 == shape(cropped));
    assert(4 == shape(trimmed));

    // the elements of each window are the view's
    assert(element_exists(cropped, 0));
    assert(element_exists(cropped, 1));
    assert(not element_exists(cropped, 2));
    assert(not element_exists(cropped, 3));
    assert(2 == cropped[0]);
    assert(3 == cropped[1]);

    assert(element_exists(trimmed, 0));
    assert(not element_exists(trimmed, 1));
    assert(element_exists(trimmed, 2));
    assert(element_exists(trimmed, 3));
    assert(0 == trimmed[0]);
    assert(2 == trimmed[2]);
    assert(3 == trimmed[3]);
  }
}
