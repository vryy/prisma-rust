! Full tensor of a stress (lstr = 1) or of a strain with engineering shear (lstr = 2).
! Shear components are in the order 12, 13, 23.
subroutine prisma_umat_tensor(s, a, lstr, ndi, nshr)
  implicit none
  integer, intent(in) :: lstr, ndi, nshr
  real(8), intent(in) :: s(ndi + nshr)
  real(8), intent(out) :: a(3, 3)
  integer :: i, j
  do j = 1, 3
    do i = 1, 3
      a(i, j) = 0
    end do
  end do
  do i = 1, ndi
    a(i, i) = s(i)
  end do
  ! 12, 13, 23
  if (nshr >= 1) a(1, 2) = s(ndi + 1) / lstr
  if (nshr >= 2) a(1, 3) = s(ndi + 2) / lstr
  if (nshr >= 3) a(2, 3) = s(ndi + 3) / lstr
  a(2, 1) = a(1, 2)
  a(3, 1) = a(1, 3)
  a(3, 2) = a(2, 3)
end subroutine prisma_umat_tensor
