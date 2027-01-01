! Principal values ps and directions an(i, :) of ps(i), by the method of Jacobi.
subroutine sprind(s, ps, an, lstr, ndi, nshr)
  implicit none
  integer, intent(in) :: lstr, ndi, nshr
  real(8), intent(in) :: s(ndi + nshr)
  real(8), intent(out) :: ps(3), an(3, 3)
  real(8) :: a(3, 3), v(3, 3), r(3, 3), theta, t, c, off
  integer :: sweep, p, q, i
  call prisma_umat_tensor(s, a, lstr, ndi, nshr)
  v = 0
  do i = 1, 3
    v(i, i) = 1
  end do
  do sweep = 1, 50
    off = a(1, 2)**2 + a(1, 3)**2 + a(2, 3)**2
    if (.not. off > 1d-32 * sum(a**2)) exit
    do p = 1, 2
      do q = p + 1, 3
        if (a(p, q) == 0) cycle
        theta = (a(q, q) - a(p, p)) / (2 * a(p, q))
        t = sign(1d0, theta) / (abs(theta) + sqrt(theta**2 + 1))
        c = 1 / sqrt(t**2 + 1)
        r = 0
        do i = 1, 3
          r(i, i) = 1
        end do
        r(p, p) = c
        r(q, q) = c
        r(p, q) = t * c
        r(q, p) = -t * c
        a = matmul(transpose(r), matmul(a, r))
        v = matmul(v, r)
      end do
    end do
  end do
  do i = 1, 3
    ps(i) = a(i, i)
  end do
  an = transpose(v)
end subroutine sprind
