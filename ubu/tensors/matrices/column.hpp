#pragma once

#include "../../detail/prologue.hpp"
#include "../../utilities/integrals/integral_like.hpp"
#include "../vectors/vector_like.hpp"
#include "columns.hpp"
#include "matrix.hpp"
#include <utility>

namespace ubu
{

// column(m, j) returns a view of column j of m
template<matrix M, integral_like J>
constexpr vector_like auto column(M&& m, const J& j)
{
  return columns(std::forward<M>(m))[j];
}

} // end ubu

#include "../../detail/epilogue.hpp"

