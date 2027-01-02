! Only an error that ends the analysis has an effect on the device.
subroutine stdb_abqerr(lop, text, intv, realv, charv)
  use prisma_umat_stop
  implicit none
  integer, intent(in) :: lop, intv(*)
  character(len=*), intent(in) :: text
  real(8), intent(in) :: realv(*)
  character(len=8), intent(in) :: charv(*)
  if (lop == -3) then
!$acc atomic write
    stopped = 1
  end if
end subroutine stdb_abqerr
