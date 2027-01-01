! The current folder.
subroutine getoutdir(name, length)
  implicit none
  character(len=*), intent(out) :: name
  integer, intent(out) :: length
  call getcwd(name)
  length = len_trim(name)
end subroutine getoutdir
