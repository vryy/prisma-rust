! Mean stress and von Mises stress.
subroutine sinv(stress, sinv1, sinv2, ndi, nshr)
  implicit none
  integer, intent(in) :: ndi, nshr
  real(8), intent(in) :: stress(ndi + nshr)
  real(8), intent(out) :: sinv1, sinv2
  integer :: i
  sinv1 = 0
  do i = 1, ndi
    sinv1 = sinv1 + stress(i)
  end do
  sinv1 = sinv1 / 3
  ! a normal stress that is not there is zero
  sinv2 = (3 - ndi) * sinv1**2
  do i = 1, ndi
    sinv2 = sinv2 + (stress(i) - sinv1)**2
  end do
  do i = ndi + 1, ndi + nshr
    sinv2 = sinv2 + 2 * stress(i)**2
  end do
  sinv2 = sqrt(1.5d0 * sinv2)
end subroutine sinv
