C     Compressible neo-Hookean material, from DFGRD1. Needs NLGEOM.
C     W = G/2 (tr C - 3) - G ln J + LAM/2 (ln J)**2
C     PROPS: Young's modulus, Poisson's ratio. No state variables.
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
      DIMENSION IR(6),IC(6),BM(3,3)
C     Row and column of the components 11, 22, 33, 12, 13, 23. Not with
C     DATA, which would keep the variables between calls.
      IR(1) = 1
      IR(2) = 2
      IR(3) = 3
      IR(4) = 1
      IR(5) = 1
      IR(6) = 2
      IC(1) = 1
      IC(2) = 2
      IC(3) = 3
      IC(4) = 2
      IC(5) = 3
      IC(6) = 3
C
      EG = PROPS(1)/(2.D0*(1.D0+PROPS(2)))
      ELAM = 2.D0*EG*PROPS(2)/(1.D0-2.D0*PROPS(2))
      DET = DFGRD1(1,1)*(DFGRD1(2,2)*DFGRD1(3,3)-DFGRD1(2,3)*DFGRD1(3,2))
     1     -DFGRD1(1,2)*(DFGRD1(2,1)*DFGRD1(3,3)-DFGRD1(2,3)*DFGRD1(3,1))
     2     +DFGRD1(1,3)*(DFGRD1(2,1)*DFGRD1(3,2)-DFGRD1(2,2)*DFGRD1(3,1))
C     B = F F**T
      DO K1=1,3
        DO K2=1,3
          BM(K1,K2) = 0.D0
          DO K3=1,3
            BM(K1,K2) = BM(K1,K2)+DFGRD1(K1,K3)*DFGRD1(K2,K3)
          END DO
        END DO
      END DO
C
C     Cauchy stress
      DO K1=1,NTENS
        STRESS(K1) = EG*BM(IR(K1),IC(K1))/DET
        IF (K1.LE.NDI) STRESS(K1) = STRESS(K1)+(ELAM*LOG(DET)-EG)/DET
      END DO
C
C     Jaumann rate of the Kirchhoff stress over J:
C     (LAM I_ij I_kl + G (I_ik B_jl + I_il B_jk + B_ik I_jl + B_il I_jk)/2)/J
      DO K2=1,NTENS
        K = IR(K2)
        L = IC(K2)
        DO K1=1,NTENS
          I = IR(K1)
          J = IC(K1)
          T = 0.D0
          IF (I.EQ.K) T = T+BM(J,L)
          IF (I.EQ.L) T = T+BM(J,K)
          IF (J.EQ.L) T = T+BM(I,K)
          IF (J.EQ.K) T = T+BM(I,L)
          DDSDDE(K1,K2) = EG*T/(2.D0*DET)
          IF (K1.LE.NDI.AND.K2.LE.NDI)
     1      DDSDDE(K1,K2) = DDSDDE(K1,K2)+ELAM/DET
        END DO
      END DO
      RETURN
      END
