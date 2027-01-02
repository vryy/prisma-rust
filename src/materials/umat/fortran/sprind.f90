! Principal values ps and directions an(i, :) of ps(i), by the method of Jacobi.
subroutine sprind(s, ps, an, lstr, ndi, nshr)
  implicit none
  integer, intent(in) :: lstr, ndi, nshr
  real(8), intent(in) :: s(ndi + nshr)
  real(8), intent(out) :: ps(3), an(3, 3)
  real(8) :: a(3, 3), theta, t, c, x, y, off, total
  integer :: sweep, p, q, i, j
  call prisma_umat_tensor(s, a, lstr, ndi, nshr)
  do j = 1, 3
    do i = 1, 3
      an(i, j) = 0
    end do
    an(j, j) = 1
  end do
  do sweep = 1, 50
    off = a(1, 2)**2 + a(1, 3)**2 + a(2, 3)**2
    total = a(1, 1)**2 + a(2, 2)**2 + a(3, 3)**2 + 2 * off
    if (.not. off > 1d-32 * total) exit
    do p = 1, 2
      do q = p + 1, 3
        if (a(p, q) == 0) cycle
        theta = (a(q, q) - a(p, p)) / (2 * a(p, q))
        t = sign(1d0, theta) / (abs(theta) + sqrt(theta**2 + 1))
        c = 1 / sqrt(t**2 + 1)
        ! columns, then rows p and q
        do i = 1, 3
          x = a(i, p)
          y = a(i, q)
          a(i, p) = c * (x - t * y)
          a(i, q) = c * (t * x + y)
        end do
        do i = 1, 3
          x = a(p, i)
          y = a(q, i)
          a(p, i) = c * (x - t * y)
          a(q, i) = c * (t * x + y)
          x = an(p, i)
          y = an(q, i)
          an(p, i) = c * (x - t * y)
          an(q, i) = c * (t * x + y)
        end do
      end do
    end do
  end do
  do i = 1, 3
    ps(i) = a(i, i)
  end do
end subroutine sprind
