! sprime = r s r^T for a stress (lstr = 1) or strain (lstr = 2).
subroutine rotsig(s, r, sprime, lstr, ndi, nshr)
  implicit none
  integer, intent(in) :: lstr, ndi, nshr
  real(8), intent(in) :: s(ndi + nshr), r(3, 3)
  real(8), intent(out) :: sprime(ndi + nshr)
  integer, parameter :: row(3) = [1, 1, 2], col(3) = [2, 3, 3]
  real(8) :: a(3, 3)
  integer :: i
  call prisma_umat_tensor(s, a, lstr, ndi, nshr)
  a = matmul(r, matmul(a, transpose(r)))
  do i = 1, ndi
    sprime(i) = a(i, i)
  end do
  do i = 1, nshr
    sprime(ndi + i) = a(row(i), col(i)) * lstr
  end do
end subroutine rotsig
