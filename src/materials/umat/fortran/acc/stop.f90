! Set on the device by XIT and STDB_ABQERR. The batch is then repeated on the CPU, where they
! print their message and end the program.
module prisma_umat_stop
  implicit none
  integer :: stopped = 0
!$acc declare create(stopped)
end module prisma_umat_stop
