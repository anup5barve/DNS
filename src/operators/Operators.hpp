#pragma once
// Finite-volume operators on the staggered grid. Along direction d, with cell
// centres c at xc(c) and faces f at xf(f) (mesh/Grid.hpp):
//
//   gradient   (cell -> face_d)  : (G p)(f) = (p(f) - p(f-1)) / dxf(f)
//   divergence (faces -> cell)   : (D u)(c) = sum_d (u_d(c+1) - u_d(c)) / dx_d(c)
//   laplacian  (any location), per direction d:
//     cell-centred along d : [(q(c+1)-q(c))/dxf(c+1) - (q(c)-q(c-1))/dxf(c)] / dx(c)
//     staggered along d    : [(q(f+1)-q(f))/dx(f)    - (q(f)-q(f-1))/dx(f-1)] / dxf(f)
//
// D(G p) is exactly the cell-centred Laplacian, which the pressure Poisson
// solve inverts. All operators are conservative (fluxes telescope over the
// control volumes) and second order on smoothly stretched grids.
//
// Laplacian caveat: its local truncation error drops to first order at cells
// next to a kink in the width distribution, where the O(h^2) face-flux errors
// stop cancelling: walls of stretched axes (ghost widths are mirrored), the
// seam of stretched periodic axes, the middle of geometric "both". These are
// O(h) of the cells, so mean errors stay second order, and so does the error
// of the solution of the discrete problem (supraconvergence). Gradient,
// divergence and advection are second order everywhere.
//
// Every operator writes out.active() only, as out = scale*op (Assign::Set) or
// out += scale*op (Assign::Add), and reads the ghost points of its inputs:
// call fillGhosts() on them first. Inputs and output must be distinct fields.
// Throws std::invalid_argument on wrong locations or mismatched grids.

#include "fields/Field.hpp"

namespace dns {

enum class Assign { Set, Add };

// out (Cell) = div(u, v, w), velocity components on FaceX, FaceY, FaceZ.
void divergence(const Field& u, const Field& v, const Field& w, Field& out, real_t scale = 1,
                Assign mode = Assign::Set);

// out (Face_d) = d(p)/dx_d, p on Cell.
void gradient(const Field& p, int d, Field& out, real_t scale = 1, Assign mode = Assign::Set);

// out = laplacian(phi), out at phi's location. Diffusion: scale = nu.
void laplacian(const Field& phi, Field& out, real_t scale = 1, Assign mode = Assign::Set);

namespace detail {
DNS_INLINE void store(real_t& o, real_t v, bool add) { o = add ? o + v : v; }

// Throws unless f is at `loc` on `grid`.
void requireLoc(const Field& f, Loc loc, const Grid& grid, const char* op);
void requireDistinct(const Field& in, const Field& out, const char* op);
} // namespace detail

} // namespace dns
