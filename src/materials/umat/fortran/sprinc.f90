! Principal values of a stress (lstr = 1) or strain (lstr = 2).
subroutine sprinc(s, ps, lstr, ndi, nshr)
  implicit none
  integer, intent(in) :: lstr, ndi, nshr
  real(8), intent(in) :: s(ndi + nshr)
  real(8), intent(out) :: ps(3)
  real(8) :: an(3, 3)
  call sprind(s, ps, an, lstr, ndi, nshr)
end subroutine sprinc
