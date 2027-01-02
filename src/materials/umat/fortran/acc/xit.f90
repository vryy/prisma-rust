subroutine xit
  use prisma_umat_stop
  implicit none
!$acc atomic write
  stopped = 1
end subroutine xit
