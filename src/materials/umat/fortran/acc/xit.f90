! In place of XIT in UMAT. A global variable would be the natural way to tell it, but those of
! a library that is loaded at run time are not on the device. So a mark in RPL tells it, which
! is not used otherwise. The batch is then repeated on the CPU, where XIT ends the program.
subroutine prisma_xit(rpl)
  implicit none
  real(8), intent(out) :: rpl
  rpl = 1.2345d300
end subroutine prisma_xit
