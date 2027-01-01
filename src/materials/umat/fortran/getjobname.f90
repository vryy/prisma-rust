subroutine getjobname(name, length)
  implicit none
  character(len=*), intent(out) :: name
  integer, intent(out) :: length
  name = 'prisma'
  length = 6
end subroutine getjobname
