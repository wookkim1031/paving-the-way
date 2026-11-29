MODULE PavingServer
    ! Command server for the paving robot.
    ! The PC writes a command into the PERS variables below over RWS and then increments cmd_id.
    ! This loop copies the command into its own variables first (so a later write cannot change a command
    ! that is already running), executes it, checks it against the workspace limits, and then sets done_id
    ! to the id of the command it actually ran. status belongs to done_id.
    ! If the program is restarted while a command was pending (stop, collision, PP reset), that command is
    ! reported as aborted (status -2), never as done.
    !
    ! cmd_type: 1 = move joint, 2 = move linear,
    !           3 = DO1:=1 = suction OFF (release), 4 = DO1:=0 = suction ON (the valve output is inverted),
    !           5 = move to joint angles (cmd_joints; used to flip the wrist away from axis 4's limit)
    ! status:   0 = ok, 1 = busy, -1 = rejected (outside limits / unknown / no vacuum signal), -2 = error

    PERS num cmd_id := 0;
    PERS num cmd_type := 0;
    PERS robtarget cmd_target := [[600,0,600],[0,0,1,0],[0,0,0,0],[9E+09,9E+09,9E+09,9E+09,9E+09,9E+09]];
    PERS jointtarget cmd_joints := [[0,0,0,0,30,0],[9E+09,9E+09,9E+09,9E+09,9E+09,9E+09]];
    PERS num cmd_speed := 50;
    PERS num done_id := 0;
    PERS num status := 0;
    PERS string status_msg := "";

    ! The vacuum valve is on output ABB_Scalable_IO_0_DO1 (confirmed on the FlexPendant 2026-11-28).
    ! Switched directly in DoVacuum: linking the name at start-up with AliasIO held the program at that line.
    ! Set to "" to report "no vacuum" instead of switching the output.
    PERS string vacuum_signal := "ABB_Scalable_IO_0_DO1";

    ! Workspace limits for the tool point, in mm in the robot base frame. The paving bed is on the
    ! robot's negative-x side (axis 1 near -170 deg). The bed lies below the Husky deck, so z >= 50 mm
    ! keeps the bare flange well above the sand. Lower lim_zmin only once the sand height is measured.
    PERS num lim_xmin := -1500;
    PERS num lim_xmax := -300;
    PERS num lim_ymin := -800;
    PERS num lim_ymax := 800;
    PERS num lim_zmin := 50;
    PERS num lim_zmax := 900;

    ! The caller selects the TCP speed for each move. These constants set the orientation speeds.
    CONST num max_rot := 30;
    CONST num max_rot_j := 60;

    VAR speeddata spd := [50,30,5000,1000];

    ! the command being executed, copied from the PERS fields when it starts
    VAR num my_id := 0;
    VAR num my_type := 0;
    VAR robtarget my_target;
    VAR jointtarget my_joints;
    VAR num my_speed := 50;

    ! Entry point. Not called "main", so the module can sit next to the existing Wizard program.
    PROC PavingMain()
        ConfL\Off;
        ! A command left over from before the start was interrupted (or never run): report it as aborted,
        ! so a client still waiting for it does not take it for a success. It is not executed.
        IF cmd_id <> done_id THEN
            status := -2;
            status_msg := "aborted: program restarted before command " + NumToStr(cmd_id, 0) + " finished";
        ELSE
            status := 0;
            status_msg := "ready";
        ENDIF
        done_id := cmd_id;
        WHILE TRUE DO
            WaitUntil cmd_id <> done_id\PollRate:=0.02;
            my_id := cmd_id;
            my_type := cmd_type;
            my_target := cmd_target;
            my_joints := cmd_joints;
            my_speed := cmd_speed;
            status := 1;
            status_msg := "busy";
            TEST my_type
            CASE 1, 2:
                DoMove;
            CASE 3, 4:
                DoVacuum;
            CASE 5:
                DoMoveJoints;
            DEFAULT:
                status := -1;
                status_msg := "unknown command";
            ENDTEST
            ! the id of the command that ran, not whatever cmd_id holds by now
            done_id := my_id;
        ENDWHILE
    ENDPROC

    PROC DoMove()
        IF NOT InLimits(my_target) THEN
            status := -1;
            status_msg := "target outside workspace limits";
            RETURN;
        ENDIF
        spd.v_tcp := my_speed;
        IF spd.v_tcp < 1 spd.v_tcp := 1;
        ! an interrupted DoMoveJoints leaves the faster rotation speed behind: set it here every time
        spd.v_ori := max_rot;
        IF my_type = 1 THEN
            MoveJ my_target, spd, fine, tool0\WObj:=wobj0;
        ELSE
            MoveL my_target, spd, fine, tool0\WObj:=wobj0;
        ENDIF
        status := 0;
        status_msg := "moved";
    ERROR
        status := -2;
        status_msg := "move error " + NumToStr(ERRNO, 0);
        RETURN;
    ENDPROC

    PROC DoMoveJoints()
        VAR robtarget p;
        ! the tool position at these joint angles must lie inside the workspace box as well
        p := CalcRobT(my_joints, tool0\WObj:=wobj0);
        IF NOT InLimits(p) THEN
            status := -1;
            status_msg := "joint target outside workspace limits";
            RETURN;
        ENDIF
        spd.v_tcp := my_speed;
        IF spd.v_tcp < 1 spd.v_tcp := 1;
        spd.v_ori := max_rot_j;
        MoveAbsJ my_joints, spd, fine, tool0\WObj:=wobj0;
        spd.v_ori := max_rot;
        status := 0;
        status_msg := "moved";
    ERROR
        status := -2;
        status_msg := "joint move error " + NumToStr(ERRNO, 0);
        RETURN;
    ENDPROC

    PROC DoVacuum()
        IF vacuum_signal = "" THEN
            status := -1;
            status_msg := "no vacuum signal configured";
            RETURN;
        ENDIF
        IF my_type = 3 THEN
            SetDO ABB_Scalable_IO_0_DO1, 1;
        ELSE
            SetDO ABB_Scalable_IO_0_DO1, 0;
        ENDIF
        status := 0;
        status_msg := "vacuum set";
    ENDPROC

    FUNC bool InLimits(robtarget t)
        RETURN t.trans.x >= lim_xmin AND t.trans.x <= lim_xmax
           AND t.trans.y >= lim_ymin AND t.trans.y <= lim_ymax
           AND t.trans.z >= lim_zmin AND t.trans.z <= lim_zmax;
    ENDFUNC
ENDMODULE
