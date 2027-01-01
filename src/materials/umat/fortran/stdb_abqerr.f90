! Message of a user subroutine: lop = 1 information, -1 warning, -2 error, -3 error that ends
! the analysis. %I, %R and %S stand for the next integer, real and string.
subroutine stdb_abqerr(lop, text, intv, realv, charv)
  use, intrinsic :: iso_fortran_env, only: error_unit
  implicit none
  integer, intent(in) :: lop, intv(*)
  character(len=*), intent(in) :: text
  real(8), intent(in) :: realv(*)
  character(len=8), intent(in) :: charv(*)
  character(len=:), allocatable :: line
  character(len=24) :: number
  integer :: i, ni, nr, ns
  select case (lop)
  case (1)
    line = 'umat    : '
  case (-1)
    line = 'warning : umat: '
  case default
    line = 'error: umat: '
  end select
  ni = 0
  nr = 0
  ns = 0
  i = 1
  do while (i <= len_trim(text))
    if (text(i:i) == '%' .and. i < len(text)) then
      select case (text(i + 1:i + 1))
      case ('I', 'i')
        ni = ni + 1
        write (number, '(i0)') intv(ni)
        line = line // trim(number)
        i = i + 2
        cycle
      case ('R', 'r')
        nr = nr + 1
        write (number, '(es14.6)') realv(nr)
        line = line // trim(adjustl(number))
        i = i + 2
        cycle
      case ('S', 's')
        ns = ns + 1
        line = line // trim(charv(ns))
        i = i + 2
        cycle
      end select
    end if
    line = line // text(i:i)
    i = i + 1
  end do
  write (error_unit, '(a)') line
  if (lop == -3) call xit
end subroutine stdb_abqerr
