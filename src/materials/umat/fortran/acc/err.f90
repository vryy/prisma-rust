! In place of STDB_ABQERR in UMAT. Only an error that ends the analysis has an effect.
subroutine prisma_err(rpl, lop, text, intv, realv, charv)
  implicit none
  real(8), intent(inout) :: rpl
  integer, intent(in) :: lop, intv(*)
  character(len=*), intent(in) :: text
  real(8), intent(in) :: realv(*)
  character(len=8), intent(in) :: charv(*)
  if (lop == -3) rpl = 1.2345d300
end subroutine prisma_err
