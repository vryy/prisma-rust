! Full tensor of a stress (lstr = 1) or of a strain with engineering shear (lstr = 2).
! Shear components are in the order 12, 13, 23.
subroutine prisma_umat_tensor(s, a, lstr, ndi, nshr)
  implicit none
  integer, intent(in) :: lstr, ndi, nshr
  real(8), intent(in) :: s(ndi + nshr)
  real(8), intent(out) :: a(3, 3)
  integer, parameter :: row(3) = [1, 1, 2], col(3) = [2, 3, 3]
  integer :: i
  a = 0
  do i = 1, ndi
    a(i, i) = s(i)
  end do
  do i = 1, nshr
    a(row(i), col(i)) = s(ndi + i)
    if (lstr == 2) a(row(i), col(i)) = s(ndi + i) / 2
    a(col(i), row(i)) = a(row(i), col(i))
  end do
end subroutine prisma_umat_tensor
