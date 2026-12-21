#include <cassert>
#include <optional>
#include <span>
#include <ubu/ubu.hpp>
#include <utility>
#include <vector>

void test_hide()
{
  using namespace ubu;

  std::vector<int> numbers = {0, 1, 2, 3, 4, 5};

  {
    // test a flag which is false

    std::span vector(numbers.data(), numbers.size());

    auto result = hide(vector, false);

    static_assert(view<decltype(result)>);

    // nothing is hidden
    assert(6 == shape(result));

    for(int i = 0; i < 6; ++i)
    {
      assert(element_exists(result, i));
      assert(i == result[i]);
    }
  }

  {
    // test a flag which is true

    std::span vector(numbers.data(), numbers.size());

    auto result = hide(vector, true);

    // the view has the vector's shape and none of its elements
    assert(6 == shape(result));

    for(int i = 0; i < 6; ++i)
    {
      assert(not element_exists(result, i));
    }
  }

  {
    // test a matrix

    std::span vector(numbers.data(), numbers.size());

    // 2 rows and 3 columns
    auto matrix = reshape(vector, ubu::int2(2,3));

    auto all_of_it = hide(matrix, false);
    auto none_of_it = hide(matrix, true);

    assert(ubu::int2(2,3) == shape(all_of_it));
    assert(ubu::int2(2,3) == shape(none_of_it));

    for(auto coord : lattice(ubu::int2(2,3)))
    {
      assert(element_exists(all_of_it, coord));
      assert(coord.x + 2 * coord.y == all_of_it[coord]);

      assert(not element_exists(none_of_it, coord));
    }
  }

  {
    // test a vector which has fewer elements than its shape

    // a window of shape 4 of a span of 3 elements
    auto vector = trim(std::span(numbers.data(), 3), 4_c);

    auto result = hide(vector, false);

    assert(4 == shape(result));

    assert(element_exists(result, 0));
    assert(element_exists(result, 2));

    // an element which the vector does not have does not exist when nothing is hidden
    assert(not element_exists(result, 3));
  }

  {
    // test a flag which says that an optional is empty

    std::span vector(numbers.data(), numbers.size());

    std::optional<int> empty;
    std::optional<int> seven = 7;

    assert(not element_exists(hide(vector, not empty), 0));
    assert(element_exists(hide(vector, not seven), 0));
  }

  {
    // test assignment through the view

    std::vector<int> copy = numbers;

    auto result = hide(std::span(copy.data(), copy.size()), false);

    for(int i = 0; i < 6; ++i)
    {
      result[i] = -1;
    }

    assert(std::vector<int>({-1, -1, -1, -1, -1, -1}) == copy);
  }

  {
    // test windows of the view

    std::span vector(numbers.data(), numbers.size());

    auto all_of_it = hide(vector, false);
    auto none_of_it = hide(vector, true);

    // a window keeps its constant shape
    auto cropped = crop(all_of_it, 4, 4_c);
    auto trimmed = trim(all_of_it, 4_c);
    auto trimmed_none = trim(none_of_it, 4_c);

    static_assert(constant_shaped<decltype(cropped)>);
    static_assert(constant_shaped<decltype(trimmed)>);
    static_assert(constant_shaped<decltype(trimmed_none)>);

    assert(4 == shape(cropped));
    assert(4 == shape(trimmed));
    assert(4 == shape(trimmed_none));

    // the window which reaches past the vector has only the elements the vector has
    assert(4 == cropped[0]);
    assert(5 == cropped[1]);
    assert(not element_exists(cropped, 2));
    assert(not element_exists(cropped, 3));

    for(int i = 0; i < 4; ++i)
    {
      assert(element_exists(trimmed, i));
      assert(i == trimmed[i]);

      assert(not element_exists(trimmed_none, i));
    }
  }
}
