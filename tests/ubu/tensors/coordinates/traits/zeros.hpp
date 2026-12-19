#include <cassert>
#include <concepts>
#include <ubu/ubu.hpp>

void test_zeros()
{
  using namespace ubu;

  {
    // zeros_v of a number is a number of the same type

    static_assert(std::same_as<const int, decltype(zeros_v<int>)>);
    assert(0 == zeros_v<int>);
  }

  {
    // zeros_v of a coordinate with two elements

    assert(ubu::int2(0,0) == zeros_v<ubu::int2>);
  }

  {
    // constant_zeros of a number is the constant zero

    static_assert(std::same_as<constant<0>, decltype(constant_zeros<int>())>);
  }

  {
    // each element of constant_zeros of a coordinate with two elements is the constant zero

    auto zeros = constant_zeros<ubu::int2>();

    static_assert(congruent<decltype(zeros), ubu::int2>);
    static_assert(std::same_as<constant<0>, std::remove_cvref_t<decltype(get<0>(zeros))>>);
    static_assert(std::same_as<constant<0>, std::remove_cvref_t<decltype(get<1>(zeros))>>);

    assert(ubu::int2(7,11) == coordinate_sum(zeros, ubu::int2(7,11)));
  }
}
