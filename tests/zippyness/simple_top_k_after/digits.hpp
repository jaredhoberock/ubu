#pragma once

#include <algorithm>
#include <bit>
#include <concepts>
#include <limits>

// a number's bits are digits of 11 bits, counted from the most significant end: digit 0 is a number's top 11 bits,
// and its last digit has the bits that remain
inline constexpr int digit_bits = 11;

// a digit's value is less than this, and a counter of a digit's values is a bucket
inline constexpr int num_buckets = 1 << digit_bits;

// the number of bits of a T
template<std::unsigned_integral T>
inline constexpr int num_bits = std::numeric_limits<T>::digits;

// the number of digits of a T
template<std::unsigned_integral T>
inline constexpr int num_digits = (num_bits<T> + digit_bits - 1) / digit_bits;

// the width of digit d of a T
template<std::unsigned_integral T>
constexpr int digit_width(int d)
{
  return std::min(digit_bits, num_bits<T> - digit_bits * d);
}

// the place of the lowest bit of digit d of a T
template<std::unsigned_integral T>
constexpr int digit_shift(int d)
{
  return num_bits<T> - digit_bits * d - digit_width<T>(d);
}

// the value of digit d of number
template<std::unsigned_integral T>
constexpr int digit_of(T number, int d)
{
  return int((number >> digit_shift<T>(d)) & T((1u << digit_width<T>(d)) - 1));
}

// number with value as its digit d
template<std::unsigned_integral T>
constexpr T with_digit(T number, int d, int value)
{
  // clear the bits of digit d, then put value there
  T bits = T((1u << digit_width<T>(d)) - 1) << digit_shift<T>(d);
  return (number & ~bits) | (T(value) << digit_shift<T>(d));
}

// the digits of number above digit d; when d is the number of digits, all of its digits
template<std::unsigned_integral T>
constexpr T digits_above(T number, int d)
{
  // no digit is above digit 0; the digits above any other begin at the lowest bit of the digit before it
  return d == 0 ? T(0) : T(number >> digit_shift<T>(d - 1));
}

// the bucket of a digit's value when the largest value comes first; and the value of that bucket
constexpr int largest_first(int value_or_bucket)
{
  return num_buckets - 1 - value_or_bucket;
}
