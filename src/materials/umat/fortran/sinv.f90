! Mean stress and von Mises stress.
subroutine sinv(stress, sinv1, sinv2, ndi, nshr)
  implicit none
  integer, intent(in) :: ndi, nshr
  real(8), intent(in) :: stress(ndi + nshr)
  real(8), intent(out) :: sinv1, sinv2
  real(8) :: d(3)
  d = 0
  d(1:ndi) = stress(1:ndi)
  sinv1 = sum(d) / 3
  sinv2 = sqrt(1.5d0 * (sum((d - sinv1)**2) + 2 * sum(stress(ndi + 1:ndi + nshr)**2)))
end subroutine sinv
