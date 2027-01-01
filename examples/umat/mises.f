C     Von Mises plasticity with linear isotropic hardening:
C     backward Euler with radial return and the consistent tangent.
C     PROPS: Young's modulus, Poisson's ratio, yield stress, hardening
C     modulus. STATEV(1): equivalent plastic strain.
      SUBROUTINE UMAT(STRESS,STATEV,DDSDDE,SSE,SPD,SCD,
     1 RPL,DDSDDT,DRPLDE,DRPLDT,
     2 STRAN,DSTRAN,TIME,DTIME,TEMP,DTEMP,PREDEF,DPRED,CMNAME,
     3 NDI,NSHR,NTENS,NSTATV,PROPS,NPROPS,COORDS,DROT,PNEWDT,
     4 CELENT,DFGRD0,DFGRD1,NOEL,NPT,LAYER,KSPT,JSTEP,KINC)
C
      INCLUDE 'ABA_PARAM.INC'
C
      CHARACTER*80 CMNAME
      DIMENSION STRESS(NTENS),STATEV(NSTATV),
     1 DDSDDE(NTENS,NTENS),DDSDDT(NTENS),DRPLDE(NTENS),
     2 STRAN(NTENS),DSTRAN(NTENS),TIME(2),PREDEF(1),DPRED(1),
     3 PROPS(NPROPS),COORDS(3),DROT(3,3),DFGRD0(3,3),DFGRD1(3,3),
     4 JSTEP(4)
      DIMENSION FLOW(6)
C
      IF (NPROPS.LT.4 .OR. NSTATV.LT.1) CALL XIT
      EMOD = PROPS(1)
      ENU = PROPS(2)
      SYIEL0 = PROPS(3)
      HARD = PROPS(4)
      EG = EMOD/(2.D0*(1.D0+ENU))
      ELAM = EMOD*ENU/((1.D0+ENU)*(1.D0-2.D0*ENU))
      EBULK = ELAM+2.D0*EG/3.D0
C
C     Elastic stiffness and trial stress
      DO K1=1,NTENS
        DO K2=1,NTENS
          DDSDDE(K2,K1) = 0.D0
        END DO
      END DO
      DO K1=1,NDI
        DO K2=1,NDI
          DDSDDE(K2,K1) = ELAM
        END DO
        DDSDDE(K1,K1) = ELAM+2.D0*EG
      END DO
      DO K1=NDI+1,NTENS
        DDSDDE(K1,K1) = EG
      END DO
      DO K1=1,NTENS
        DO K2=1,NTENS
          STRESS(K2) = STRESS(K2)+DDSDDE(K2,K1)*DSTRAN(K1)
        END DO
      END DO
C
      CALL SINV(STRESS,SHYDRO,SMISES,NDI,NSHR)
      SYIELD = SYIEL0+HARD*STATEV(1)
      IF (SMISES.LE.SYIELD) RETURN
C
C     Radial return
      DO K1=1,NDI
        FLOW(K1) = (STRESS(K1)-SHYDRO)/SMISES
      END DO
      DO K1=NDI+1,NTENS
        FLOW(K1) = STRESS(K1)/SMISES
      END DO
      DEQPL = (SMISES-SYIELD)/(3.D0*EG+HARD)
      STATEV(1) = STATEV(1)+DEQPL
      SNEW = SYIELD+HARD*DEQPL
      SPD = SPD+DEQPL*(SYIELD+SNEW)/2.D0
      DO K1=1,NDI
        STRESS(K1) = FLOW(K1)*SNEW+SHYDRO
      END DO
      DO K1=NDI+1,NTENS
        STRESS(K1) = FLOW(K1)*SNEW
      END DO
C
C     Consistent tangent
      EFFG = EG*SNEW/SMISES
      EFFLAM = EBULK-2.D0*EFFG/3.D0
      EFFHRD = 3.D0*EG*HARD/(3.D0*EG+HARD)-3.D0*EFFG
      DO K1=1,NDI
        DO K2=1,NDI
          DDSDDE(K2,K1) = EFFLAM
        END DO
        DDSDDE(K1,K1) = EFFLAM+2.D0*EFFG
      END DO
      DO K1=NDI+1,NTENS
        DDSDDE(K1,K1) = EFFG
      END DO
      DO K1=1,NTENS
        DO K2=1,NTENS
          DDSDDE(K2,K1) = DDSDDE(K2,K1)+EFFHRD*FLOW(K2)*FLOW(K1)
        END DO
      END DO
      RETURN
      END
