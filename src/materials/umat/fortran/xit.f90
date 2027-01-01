! Ends the program, as in Abaqus.
subroutine xit
  use, intrinsic :: iso_fortran_env, only: error_unit
  implicit none
  integer :: ios
  write (error_unit, '(a)') 'error: the user subroutine ended the analysis (XIT)'
  flush (6, iostat=ios)
  flush (7, iostat=ios)
  call exit(1)
end subroutine xit
