#pragma once

#include "../../detail/prologue.hpp"
#include "../../utilities/integrals/integral_like.hpp"
#include "../vectors/vector_like.hpp"
#include "matrix.hpp"
#include "rows.hpp"
#include <utility>

namespace ubu
{

// row(m, i) returns a view of row i of m
template<matrix M, integral_like I>
constexpr vector_like auto row(M&& m, const I& i)
{
  return rows(std::forward<M>(m))[i];
}

} // end ubu

#include "../../detail/epilogue.hpp"

