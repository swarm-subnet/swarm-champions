import heapq
import math
import os
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation, convolve
HERE = Path(__file__).resolve().parent


_BAKED = {'TF2_FACE_TARGET_M': 14.0, 'TF2_GUARD': 1.0, 'TF2_HELD_REPORT': 1.0, 'TF2_KEEP_OFF_FIX': 1.0, 'TF2_LOW_SAFE_M': 0.0, 'TF2_ONE_BODY': 1.0, 'TF2_PART_FOOT_M': 0.5, 'TF2_TALL_PICK_M': 0.8, 'TF2_UNDER_BUDGET': 100.0, 'TF2_UNDER_BUDGET_DAY': 100.0, 'TF2_UNDER_CHAIN_M': 14.0, 'TF2_UNDER_CHAIN_PICK': 1.0, 'TF2_UNDER_HEIGHT_M': 2.5, 'TF2_UNDER_LATE': 1.0, 'TF2_UNDER_SAFE_M': 0.0}


def _knob(name, default):
    # The candidate's own values, fixed when it was packaged (tools/bake_knobs.py).
    # Nothing is read from the environment.
    return float(_BAKED.get(name, default))


ACTION_DIM = 26
CRUISE_M = 9.3
MAX_MPS = 4.0
BRAKE_MPS2 = 1.5
YAW_MAX_DPS = 90.0
YAW_KP, YAW_KD = (1.6, 0.45)
SPIN_TILT_DEG = -45.0
SPIN_FRAMES = 8
GIMBAL_RANGE = (-90.0, 90.0)
GRID_M = 1.0
EDGE_CLEAR_M, CROWN_CLEAR_M = (3.0, 3.0)
SAFE_R_M = 5.5
PERSON_TOP_M = 2.0
BODY_M = 1.5
UNKNOWN_RISE_M = 3.0
PERSON_CLEAR_M = 6.5
DOCK_CLEARED_M = 6.5
CLEAR_PIX_M = float(os.environ.get('TF_CLEAR_PIX_M', '0.040'))
COVER_PIX_M = 0.5 / 6.0
COLOUR_FOV = (82.0, 640, 480)
WIDE_F = 0.5 * math.hypot(640, 480) / math.tan(math.radians(82.0 / 2))
ZOOM_F = {3: 0.5 * math.hypot(640, 480) / math.tan(math.radians(35.0 / 2)), 7: 0.5 * math.hypot(640, 480) / math.tan(math.radians(15.0 / 2))}
THERMAL_F = 0.5 * math.hypot(640, 512) / math.tan(math.radians(45.0 / 2))
CAMERA_FORWARD_M, CAMERA_BELOW_M = (0.16, 0.04)
DET_THR = 0.35
WIDE_MIN_PX = float(os.environ.get('TF_WIDE_MIN_PX', '28'))
WIDE_MIN_SCORE = 0.45
WIDE_SMALL_PX = 12.0
SMALL_NEED, SMALL_SAME_M, SMALL_KEEP_S = (2, 1.5, 60.0)
SMALL_SURE = 0.7
ZOOM_MIN_PX = 40.0
ZOOM_SCORE = 0.5
ZOOM_SCORE2 = 0.4
LENS7_FROM_M = 36.0
STANDING_MIN_M = 1.25
LOC_HEAD = int(os.environ.get('TF_LOC_HEAD', '1'))  # u145L2: 0 king, 1 apply the report head (always), 2 shadow (log only), 3 apply only when P(occluded) > 0.5
BOX_HEAD = int(os.environ.get('TF_BOX_HEAD', '0'))  # u134V: box head OFF (F4 component read: net 0)  # u145S: 1 replace the pressed thermal box with the box head's box (always), 0 = u145L3
P1_RULE = int(os.environ.get('TF_P1', '1'))  # u134V: P1 on  # u145T (fable_r6 5.1): 1 withhold a press within P1_M of a point this flight already pressed (or withheld); 0 = u145S
P1_M = 0.4  # u145T: radius of rule P1 (m)
ORACLE_MIN_PIXELS = {'feed': 120, 'zoom': 400, 'thermal': 300}
THERMAL_SCORE, THERMAL_MIN_PX = (0.5, 24)
TT_SCORE, TT_MIN_PX, TT_EARLIER = (0.6, 40.0, 1)
THERMAL_LOOKS = 2
SENSES_AGREE_M = 1.5
ZZ_SCORE = 0.5
REPORT_BOX_SCORE = 0.7
OFF_GROUND_MPS = 2.0
RIVAL_SCORE, RIVAL_IOU, RIVAL_SIZE = (0.35, 0.25, 1.3)
STEADY_SCORE, STEADY_SIZE = (0.55, 1.2)
FIELD_HEIGHTS = 'field_heights.npz'
DOCK_PAD_M = 0.51
FIELD_MATCH_M = 0.3
AREAS_FILE = 'tf2_areas.npz'
DOCK_ZERO_M = 0.56
BODY_LOW_MOST_M, BODY_HIGH_MOST_M, BODY_HIGH_LEAST_M = (1.15, 1.75, 0.35)
SURVEY_PLACE = True
PULL_IN_M, PULL_EDGE_M = (14.0, 2.0)
LASER_BY_HEIGHT = True
BODY_LOW_LEAST_M, BODY_REACH_M = (0.2, 1.9)
MARK_SETS = ((0.3, 0.6), (0.45, 0.6), (0.3, 0.45))
FROM_LOWBOX_N = 6
MATE_IOU = 0.2
BLANK_RUN_N = 6
LOST_TRIES = 2
BEAST_NEAR_PX = 110.0
GROUP_REACH_M, PAIR_WALK_M = (2.6, 1.35)
LOCATE = True
LOCATE_MIN_CELLS, LOCATE_SPAN_M, LOCATE_MORE_CELLS, LOCATE_CAP = (50, 30.0, 25, 80)
LOCATE_RMS_M, LOCATE_RATIO, LOCATE_GAP_M = (0.3, 1.35, 0.05)
LOCATE_REVOKE_M, LOCATE_CHECK_N = (0.45, 15)
COVER_LEAST_CROWNS = 4
FROM_LOOK = True
FROM_SCORE, FROM_MIN_PX = (0.6, 24.0)
FROM_CROWN_M = 2.0
FROM_COLOUR_SCORE, FROM_COLOUR_PX = (0.6, 28.0)
FROM_HERE_M = 1.5
FROM_BLANK_N = 4
SIDE_KEEP_M = 3.5
UNDER_CHECK_M = 6.5
COMP_FOOT = 0.0
TALL_GUARD = 0.0
WPAIR_GUARD = 0
WPAIR_HYP_M = 3.0
HOLD_POSE = 0
HOLD_POSE_M = (1.0, 1.5, 1.15, 1.8, 1.5)
EYE_RETRY = 0
EYE_RETRY_S = 20.0
EYE_RETRY_PAD = 1.0
APPROACH_A, APPROACH_D0, APPROACH_V0 = (0.0, 0.2, 0.15)
HC_AIMED_S = 2.1
EYE_VIEW = 1
EYE_TRIES = 2
EYE_MIN_M, EYE_MAX_M = (5.0, 40.0)
WPAIR = 15
WPAIR_M = (1.5, 9.0, 0.97)
UNDER_BOX = 0
UNDER_FRONT_M = 0.0
UNDER_FOOT = 0
UNDER_FOOT_M = (2.5, 3.0, 0.3)
UNDER_FOOT_PX_M = 0.0
UNDER_SURE = (_knob('TF2_UNDER_SURE', 0.6), _knob('TF2_UNDER_SURE_STEADY', 0.5))
UNDER_SCORE_DAY, UNDER_MIN_PX_DAY = (0.0, 0.0)
WALKER_ZONE = int(_knob('TF2_WALKER_ZONE', 0))
WALKER_ZONE_M = _knob('TF2_WALKER_ZONE_M', 10.0)
# TF2_ONE_BODY=1: a track near someone already reported is set aside (visited only when nothing surer is left) while
# the frames say it is that person seen again: no frame since his report shows one box on his pin and another on the
# track at once, and either his pin was last seen empty and the track lies within ONE_BODY_M of it, or it was last
# seen held and the track lies ONE_BODY_HELD_M from it. MEASURED 2026-12-07 on UID 145's 685 bank-2 flights with
# nobody under a tree (tools/wsl/probes/visits.py, 5,027 visits, 31.6 s a flight in visits that end in no new valid
# report): 508 visits so set aside, 9.5 s a flight, two in three of them after 110 s; 4 of the 508 ended in a new
# valid report. With the pilot's own record of two boxes in one frame in place of the frames, 19 did.
# A track inside a crown circle is never set aside by it: someone under a tree is seldom in a frame with anyone, and
# on bank 1's under-tree flights 4 of 30 such visits ended in a new valid report.
ONE_BODY = int(_knob('TF2_ONE_BODY', 0))
ONE_BODY_M, ONE_BODY_HELD_M, ONE_BODY_ZONE_M, ONE_BODY_AFTER_S = (_knob('TF2_ONE_BODY_M', 6.0), (3.0, 6.0), 10.0, 3.0)
SEEN_AWAY_M, SEEN_AWAY_N, SEEN_AWAY_S = (20.0, 3, 1.0)
UNDER_CHAIN_M, UNDER_CHAIN_MPS = (_knob('TF2_UNDER_CHAIN_M', 0.0), 2.0)
# TF2_UNDER_CHAIN_PICK=1 (with TF2_UNDER_CHAIN_M): when a look under crowns is over, the next place is sought among
# those a straight low flight of UNDER_CHAIN_M reaches, weighed by what that costs (the way at UNDER_CHAIN_MPS and
# UNDER_CHAIN_COST_S for the pan), and taken when it pays better than the place a climb would lead to. As flown the
# chain asks whether the one place the whole search prefers happens to lie that near, which it did on 2 of 21
# flights (2026-12-05). MEASURED 2026-12-07 on the fields of 208 seeds, no flight: within 30 s, looks from 2.5 m that
# stay low between places put 0.67 of the people under trees in a look's reach, looks from 4 m that climb 0.55.
UNDER_CHAIN_PICK, UNDER_CHAIN_COST_S = (int(_knob('TF2_UNDER_CHAIN_PICK', 0)), _knob('TF2_UNDER_CHAIN_COST_S', 5.0))
LASER_FOOT_M = 0.0
STRAFE_PIN_RAY_M = 0.0
STRAFE_PIN_DEG = 0.0
STRAFE_PIN_SKIP_M = 0.0
LASER_BOX_MARGIN = -1.0
UNDER_COLOUR, UNDER_COLOUR_SCORE, UNDER_COLOUR_MIN_PX = (0, 0.5, 14.0)
UNDER_STRAFE_M, UNDER_STRAFE_BOTH, UNDER_STRAFE_MPS = (_knob('TF2_UNDER_STRAFE_M', 4.0), int(_knob('TF2_UNDER_STRAFE_BOTH', 0)), 2.0)
UNDER_STRAFE_NIGHT = 1
# TF2_FACE_TARGET_M: within this many metres of a visit's viewpoint the aircraft turns to the person and sets the
# camera's tilt while it still flies (the base's own switch, off as published). MEASURED 2026-12-07 on 64 reported
# visits with a trace: 3.4 s pass between arriving at the viewpoint and the first moment the camera is held on him,
# of the 5.3 s a visit's look takes; a flight makes 8.3 visits.
FACE_TARGET_M = _knob('TF2_FACE_TARGET_M', 0.0)
AIM0_TOL_DEG, AIM0_RATE_DPS = (3.0, 3.0)
UNDER_PHASE_T0_DAY, UNDER_PHASE_T1_DAY, UNDER_BUDGET_DAY_S = (_knob('TF2_UNDER_T0_DAY', 80.0), _knob('TF2_UNDER_T1_DAY', 110.0), _knob('TF2_UNDER_BUDGET_DAY', 60.0))
UNDER_WEIGHT_DAY = _knob('TF2_UNDER_WEIGHT_DAY', 1.0)
# TF2_UNDER_SAFE_M, TF2_LOW_SAFE_M: how far a low place must lie from open ground that no frame has shown yet (6 m as
# flown; 0: only the place itself must have been seen). MEASURED 2026-12-07 on 300 taped under-tree flights and
# their sight fields (tools/wsl/probes/under_choice.py): the rule forbids a look under crowns outright at 138 of
# 732 choices and moves 307 of the other 471. Of the 609 places the same arithmetic takes without it, none has
# someone standing within 5.5 m (the four within are the starting places of walkers), and they show 148 of the 279
# people under trees where the places taken show 115.
UNDER_SAFE_M = _knob('TF2_UNDER_SAFE_M', 6.0)
# TF2_KEEP_OFF_FIX=1: a transit keeps off a person by the ground measured at that person. As flown, the radius a
# transit at cruise keeps from a tracked person is worked out from the map's ground at his cell, and that ground is
# one plane fitted to the last 600 readings under the aircraft: where the ground rises towards him the plane is too
# low from afar, the radius is nought and the path is laid through his column. MEASURED 2026-12-07 on seed 126321
# (/root/sn124/tapes/near_nt2, shown to the pilot with a probe): the plane has his ground at 1.2 m when the path is
# planned, his own fix has it at 3.06 m; the aircraft passes 2.46 m across from him 4.6 m over his head (5.2 m;
# under 5.0 m the seed scores zero), and the champion's own 1,482 flights on record hold two zero seeds of this
# kind. With the switch a person whose fix gives his ground is kept off by that ground where it is the higher.
KEEP_OFF_FIX = int(_knob('TF2_KEEP_OFF_FIX', 0))
SIDE_ALL, SIDE_ALL_KEEP_M = (0, 3.5)
THERMAL_WIDE_MIN_PX = 20
LOW_TRIES = 2
HELD_RETRY_S, HELD_MAX = (_knob('TF2_HELD_RETRY_S', 0.0), int(_knob('TF2_HELD_MAX', 1)))
CR_PAD_M = 0.0
FIELD_DOUBT_M = 0.8
TRACE = bool(os.environ.get('TF2_TRACE'))
CAND_LOG = bool(os.environ.get('TF2_CANDS'))
THERMAL_REPORT = (HERE / 'tf2_thermal.onnx').exists()
V2_LOOK = True
LASER_PAIR_M = 0.3
LASER_SETTLE_S = 0.25
AIM2_TOL_DEG = 0.8
CENTRE_IN = ((0.22, 0.78), (0.15, 0.75))
WIDE_AIM_PX = 200.0
NO_GLANCE = True
UNDER_SEARCH = True
UNDER_CORE_SHARE, UNDER_CORE_PAD_M = (0.7, 0.5)
UNDER_NEAR_M, UNDER_FAR_M = (5.0, _knob('TF2_UNDER_FAR_M', 16.0))
UNDER_MIN_CELLS, UNDER_COST_S = (int(_knob('TF2_UNDER_MIN_CELLS', 6)), _knob('TF2_UNDER_COST_S', 12.0))
UNDER_WEIGHT = _knob('TF2_UNDER_WEIGHT', 1.0)
# How many times the under-crown cells are searched: once every cell has been looked at from one low viewpoint, a
# further round looks again from viewpoints at least UNDER_AGAIN_M from every earlier one. MEASURED 2026-12-05
# (tools/wsl/sight.py, 20 people): one low look from a place a drone may fly sees someone under a tree clearly
# 70 to 90 % of the time, so one round leaves a tenth to a third of them unseen.
UNDER_ROUNDS, UNDER_AGAIN_M = (int(_knob('TF2_UNDER_ROUNDS', 1)), _knob('TF2_UNDER_AGAIN_M', 7.0))
# The sight model. With UNDER_MODEL on, every under-crown cell keeps the chance that someone standing there has not
# been seen yet, and a low look lowers it by the chance that look would have shown him. MEASURED 2026-12-05 with
# tools/wsl/sight.py (1,844 places a drone may be, 20 people under trees, eye 3 m over the ground): he shows a
# hundred pixels of a wide frame from 0.81 to 0.96 of the places within 12 m and 0.67 to 0.72 of those 12 to 17 m
# away; from 0.89 of them when he stands within 3 m of his crown's rim on the side looked from, 0.47 at 3 to 5 m;
# another crown on the line of sight changes nothing at that height. Viewpoints are then chosen by the chance they
# add, so a big crown is looked into from more than one side and a look already taken is not paid for twice.
UNDER_MODEL = int(_knob('TF2_UNDER_MODEL', 0))      # 2: the chances are the sight table's (SIGHT_P) and not the four below
UNDER_Q_DONE, UNDER_MIN_GAIN = (_knob('TF2_UNDER_Q_DONE', 0.25), _knob('TF2_UNDER_MIN_GAIN', 3.0))
UNDER_P_NEAR, UNDER_P_FAR_M, UNDER_P_FAR = (0.88, 12.0, 0.8)
UNDER_P_DEEP_M, UNDER_P_DEEP, UNDER_P_DEEPER_M, UNDER_P_DEEPER = (3.0, 0.5, 5.0, 0.3)
# Evidence. A person-shaped box, however weak or far, whose line of sight passes body-high over under-crown cells
# makes those cells UNDER_EVID times likelier to hold someone: no animal lives under a crown (the task's guide),
# and MEASURED 2026-12-05 two of the champion's seven misses on 14 seeds were sightings it never took up (47
# thermal frames from 30 m on seed 124032, five colour frames on 124049). The low search then goes there first,
# and looks from the side the sighting came from are known to work.
UNDER_EVID, UNDER_EVID_SCORE = (_knob('TF2_UNDER_EVID', 5.0), _knob('TF2_UNDER_EVID_SCORE', 0.35))
# The trunk rule. Nobody stands at a trunk: the task puts someone under a tree at least min(1.2 m, 0.4 r) from the
# centre of its crown circle (upstream test_field_v2/cover.py, UNDER_CORE_M and UNDER_CORE_SHARE), someone beside one
# outside the circle, everyone else clear of it. A body placed nearer a crown's centre than that, less TRUNK_SLACK_M
# for our own error, is a laser reading on the trunk, not on him, and is not reported from. MEASURED 2026-12-05: the
# champion's one false alarm on the 60 development seeds (124016, 3.2 m off) and the same report in two of our arms
# named a point 0.22 to 0.29 m from the centre of the next crown, whose trunk stood on the line of sight 3.3 m in
# front of the person. Only where the site map lists single trees (64 rows means crowns were merged).
TRUNK_RULE, TRUNK_SLACK_M = (int(_knob('TF2_TRUNK_RULE', 0)), _knob('TF2_TRUNK_SLACK_M', 0.35))
# A second thermal detector that speaks only for people at trees (tf2_thermal_trees.onnx, when the knob is on and the
# file is there). The published detector answers everywhere else, so a field without trees is flown exactly as
# the champion flies it, and on a wooded field a frame changes only where the specialist puts a person whose feet
# stand within TREE_DET_PAD_M of a crown circle. MEASURED 2026-12-05 (shadow judge): the published detector scores
# 0.06 to 0.26 on a crouching man under a tree who fills 1,500 pixels of the frame.
TREE_DET, TREE_DET_PAD_M, TREE_DET_SCORE = (int(_knob('TF2_TREE_DET', 0)), _knob('TF2_TREE_DET_PAD_M', 1.5), _knob('TF2_TREE_DET_SCORE', 0.35))
# TREE_DET 2 asks the specialist only for a second opinion: at a look at someone who stands at a tree, once the
# published detector has come back empty-handed or unsure SECOND_AFTER times there, and only on a frame in which it
# has no box of SECOND_SKIP or more near the middle. Where the two agree on a box the published corners are kept
# and the higher score counts; a box only the specialist has is added. Everything else a flight does is the
# champion's, frame for frame, until that moment; the counts kept below say on which flights it ever came.
SECOND_AFTER, SECOND_SKIP, SECOND_TRACK_PAD_M = (int(_knob('TF2_SECOND_AFTER', 2)), _knob('TF2_SECOND_SKIP', 0.6), _knob('TF2_SECOND_TRACK_PAD_M', 3.0))
# When the laser pair fails at a tree (its two shots lie apart: one is on him, the other has passed him through the
# leaves), the point his box's foot stands on and the one shot that agrees with it say where he is. MEASURED
# 2026-12-05 (shadow judge, 98 flights): of 32 such tries under trees the box was the judge's in all 32, one shot
# was on him in 26, and the foot point alone was within a metre of him in 23. Off unless the knob is set.
FOOT_SHOT, FOOT_SHOT_M = (int(_knob('TF2_FOOT_SHOT', 0)), _knob('TF2_FOOT_SHOT_M', 0.7))
# A look under the trees reads its thermal frames only while it pans or strafes; the frames of the way down (and
# any other the look does not use) were thrown away with whatever they showed. MEASURED 2026-12-05 (seed 125013):
# a man under a tree 22 m off stood in five such frames, boxed at 0.54 to 0.75, and was never tracked. With the
# knob on those frames are read as any wide thermal frame is.
DOWN_SEES = int(_knob('TF2_DOWN_SEES', 0))
UNDER_STAND_SHARE, UNDER_KEEP_M = (0.75, 5.3)
UNDER_HEIGHT_M, UNDER_TILT_DEG, UNDER_PAN_DPS = (_knob('TF2_UNDER_HEIGHT_M', 3.5), _knob('TF2_UNDER_TILT_DEG', -14.0), _knob('TF2_UNDER_PAN_DPS', 36.0))
UNDER_SLOPE_MAX_DEG = 12.0
UNDER_SCORE, UNDER_MIN_PX, UNDER_TRIES = (0.5, 26.0, 2)
THERMAL_FIRST = True
REPORT_T_SCORE, STEADY_T_SCORE = (0.7, 0.6)
T_FIRST_FRAMES, LAY_WIDE_S = (6, 1.2)
LOW_ROUND = (0.0, -20.0, 20.0, -40.0, 40.0)
LOW_WIDE_AIM_PX, LOW_REPORT_M, LOW_T_SCORE = (320.0, 19.0, 0.75)
LOW_GAP_M, LOW_TRUNK_M = (3.2, 0.6)
FAR_REACH_M, FAR_REPORT_M, FAR_MIN_PX, FAR_TOL_DEG = (45.0, 45.0, 24.0, 0.5)
FAR_FROM_M = 17.0
LOW_LOOK = True
LOW_CROWN_M = 0.5
LOW_AFTER_M = 3.0
LOW_VIEW_M = (13.0, 11.0, 15.0, 9.0, 17.0, 7.5)
LOW_HEIGHT_M = _knob('TF2_LOW_HEIGHT_M', 4.0)
LOW_SAFE_M = _knob('TF2_LOW_SAFE_M', 6.0)
# The sight table: how often a low eye (2.5 m over the ground) shows someone who stands under a tree at 1,000
# thermal pixels, by the eye's distance from him across the ground (rows: under 7 m, 7 to 9, 9 to 11, 11 to 13, 13
# to 16, 16 to 20, farther) and by how much of his own crown lies between him and its rim on the way to the eye
# (columns: under 1.5 m, to 2.5, to 3.5, to 5, to 7, more). MEASURED 2026-12-07 on the sight fields of 232 seeds,
# 215 people, 24,356 eyes (tools/wsl/sightfield.py; docs/journal/2026-12-07.md): the same people show clearly from
# 0.51 of the places the rule below chooses at LOW_VIEW_M and 4 m, and from 0.77 of the places this table chooses
# at 2.5 m. It is a statistic of how these trees hide people, as a detector's weights are a statistic of how people
# look: nothing in it knows a seed or a place.
SIGHT_D_M = (7.0, 9.0, 11.0, 13.0, 16.0, 20.0)
SIGHT_DEEP_M = (1.5, 2.5, 3.5, 5.0, 7.0)
SIGHT_P = np.array([[0.98, 0.98, 0.86, 0.79, 0.63, 0.51], [0.91, 0.91, 0.85, 0.77, 0.56, 0.45], [0.89, 0.89, 0.71, 0.71, 0.51, 0.41], [0.79, 0.79, 0.65, 0.62, 0.43, 0.28], [0.65, 0.54, 0.53, 0.52, 0.37, 0.28], [0.24, 0.24, 0.26, 0.26, 0.23, 0.23], [0.01, 0.01, 0.01, 0.01, 0.01, 0.01]])
# TF2_LOW_MODEL=1: the place a low look at someone under a crown is taken from is the allowed place within
# LOW_MODEL_M of him where the table's chance, less LOW_MODEL_WAY a metre of flight, is highest, and not the nearest
# place on a ring of 13 m. A side already looked from in vain is not looked from again.
LOW_MODEL = int(_knob('TF2_LOW_MODEL', 0))
LOW_MODEL_M, LOW_MODEL_WAY = ((_knob('TF2_LOW_NEAR_M', 6.5), _knob('TF2_LOW_FAR_M', 16.0)), 0.004)
# TF2_LOW_SURE: the score from which a thermal box of a low look is sure enough to report from, in place of 0.75 (or
# 0.6 steady, or 0.6 under a crown). MEASURED 2026-12-07 on the first 27 flights with low looks from nearer and
# lower: of 59 judged tries the box fitted the judge's in 28 of 28 at 0.85 or more and in 23 of 26 from 0.6 to 0.85,
# and the three reports refused there were three of the five sent under 0.85. On UID 145's 1,482 flights: 532 of
# 539 and 556 of 584.
LOW_SURE = _knob('TF2_LOW_SURE', 0.0)
# TF2_UNDER_LATE=1: a look under crowns may begin until the clock itself leaves no time for one. As flown, none
# begins once the way home and 22 s are all that is left, and the landing is then given up for other work anyway:
# MEASURED 2026-12-07 on 300 taped under-tree flights, 2.08 times a flight a look was wanted, nothing waited, and
# it was "too late" by that rule; half the ground under crowns is never looked under.
UNDER_LATE = int(_knob('TF2_UNDER_LATE', 0))
# TF2_UNDER_ANY_CELL=1: a place to look from is sought among the cells between when every third cell each way
# holds none (0.31 times a flight on the same flights the coarse grid was all that stood between the pilot and a
# look).
UNDER_ANY_CELL = int(_knob('TF2_UNDER_ANY_CELL', 0))
MARKS_DOWN = (0.3, 0.6)
LASER_TRIES = 3
MAX_REPORT_M = 17.0
LASER_RISE_M = 0.12
LASER_STEEP, LASER_ACROSS_M = (0.5, 1.2)
AIM_DOWN = 0.45
LOOK_SCORE, LOOK_ZOOMS = (0.4, 6)
FIELD_IN_M = 1.0
NIGHT_TLOOKS = 6
NIGHT_LIGHT = 0.08
GROUP_M = 3.0
UNDER_SAME_M = 2.2
MATE_M = 2.5
STILL_RULE = True
STOP_NEAR_M, CALM_AWAY_M, CALM_FREE_S = (11.7, 17.5, 4.5)
STILL_SAME_M = 0.6
KNOWN_WALKER_RULE, KNOWN_WALKER_M = (True, _knob('TF2_KNOWN_WALKER_M', 6.0))
# Two of the champion's report checks that, on 210 of its own flights, stopped 33 tries the judge would have taken and
# none it would have refused (docs/journal/2026-12-05.md, fourth session): each is counted where it fires, and a knob
# leaves it out. Off-default values are for arms of an experiment, not adopted.
HEIGHT_GATE, FROM_FIX_GATE = (int(_knob('TF2_HEIGHT_GATE', 1)), int(_knob('TF2_FROM_FIX_GATE', 1)))
# A visit that found nothing is a verdict on the point that was looked at, not on the track. MEASURED 2026-12-06 (seed
# 125700: a man crouching in the open, in 75 frames): a look keeps the aim it started with, the track had been placed
# 7 m beyond him from afar over ground taken for lower than it is, the aircraft stopped right above him and looked
# 7 m on (six thermal looks, two zooms, nobody), and the last frame of the visit put the track within 0.4 m of him,
# where it was seen 71 times and never tried again. With the knob such a verdict lapses, once a track, when the track
# is more than twice this many metres from the point that was looked at, or the ground under it differs from the
# ground looked at by more than this many. 'lapse_would' counts where it would (at LAPSE_WOULD_M), knob or no knob.
LAPSE_M, LAPSE_WOULD_M = (_knob('TF2_LAPSE_M', 0.0), 1.5)
# Where the champion's reports are refused (MEASURED 2026-12-06, 4,927 reports on 984 of its flights, 22 refused): a
# point named from two laser shots at body height that are far apart ('tall': 5 valid and 5 refused where the shots
# are more than 0.8 m apart, 333 valid and 1 refused where they are nearer), and a box the detector scores under 0.60
# (37 valid and 9 refused; 4,868 and 13 above). TF2_TALL_ACROSS_M is how far apart two such shots may be and still
# be one body (the champion: 1.2); TF2_SURE_FLOOR is a score under which no box is sure enough to report from (the
# champion: none). 'tallfar_would' and 'floor_would' count where 0.8 m and 0.60 would act, knobs or no knobs.
TALL_ACROSS_M, TALL_WOULD_M = (_knob('TF2_TALL_ACROSS_M', 1.2), 0.8)
# Holding such a report back was the wrong cure (MEASURED the same day on a seed the rule had not seen, 126346: the
# pair it held was the right one, and the pair taken two seconds later named a point 1.2 m off). Of two shots at body
# height that far apart one is on the body and one is not, and the champion always names the second. With
# TF2_TALL_PICK_M set, a pair further apart than that names the shot nearer the foot of the box instead: over all
# flights flown by then, 21 of 23 such points valid against 13 as the champion names them, and no report is held.
# 'tallpick_would' counts the pairs over 0.8 m where the other shot would be named.
TALL_PICK_M = _knob('TF2_TALL_PICK_M', 0.0)
# TF2_PART_FOOT_M: a thermal box too small for a body ('part-box') is, at a low look, often a body half behind a
# trunk: the judge's box is the part that shows. MEASURED 2026-12-07 on every try of the arm nt2 (301 under-tree
# flights of bank 1, 2,621 tries; tools/wsl/tries.py): at a low look the check stops 48 tries the judge would have
# taken and 20 it would have refused; where the foot of the box lies within 0.5 m of the point named it is 20 and
# none (16 and none in the champion's own flights of those seeds), and four people who were never credited had such
# a try. With the knob set (metres) such a try goes on to the later checks instead of ending there.
# 'partfoot_would' counts where 0.5 m would act, knob or no knob.
PART_FOOT_M, PART_FOOT_WOULD_M = (_knob('TF2_PART_FOOT_M', 0.0), 0.5)
# Two more of the pilot's report checks, counted on every judged try on record (MEASURED 2026-12-06 evening: 10,565
# tries on the 1,370 bank-1 flights of UID 89, UID 145 and the two night arms). (a) A report held after two looks at
# the neighbours' homes ('held'): 7 tries, the judge would have taken all 7, and 6 of those people were never credited.
# With TF2_HELD_REPORT such a report is sent. (b) Two laser shots that do not make a pair ('laser-apart',
# 'laser-flat'): the pilot names nothing and looks again, 865 times on people not yet credited. Four estimates of
# where the body stands are in hand by then (the two shots, the foot of the box on the ground, the track); where one
# of them has two of the others within 0.3 m, naming it would have been valid 277 times and refused twice, and 6
# people who were never credited had such a try. With TF2_AGREE_M set (metres) that point is named and every later
# check runs as it does. Taken at a track's first such failure the rule acts on one flight in seven, mostly to send a
# few seconds early what the next look sends anyway; from its third failure on (TF2_AGREE_AFTER, the default) it acts
# on one flight in thirty-five: 42 valid, none refused, and 4 of the 6 people. 'heldrep_would' and 'agree_would' count
# where each would act (at 0.3 m, from the third failure), knob or no knob.
HELD_REPORT = int(_knob('TF2_HELD_REPORT', 0))
AGREE_M, AGREE_WOULD_M, AGREE_NEED, AGREE_AFTER = (_knob('TF2_AGREE_M', 0.0), 0.3, 2, int(_knob('TF2_AGREE_AFTER', 3)))
SURE_FLOOR, SURE_WOULD = (_knob('TF2_SURE_FLOOR', 0.0), 0.6)
# A guard on compute (2026-12-06). A validator gives a frame's five decisions 500 ms of baseline-equivalent compute
# between them; a decision that takes its window past that is struck (the answer is thrown away and act() is asked
# again with the same observation), and fifteen strikes abandon the seed with every person on it counted as missed,
# the ones already reported included. A host's speed is measured once and used for up to six hours (upstream
# batch.py), so a host can be slower than it believes. MEASURED on 361 of the champion's own flights: on a host as
# calibrated 1 flight passes fifteen strikes, on one a quarter slower 32. A decision asked twice is the one sign a
# pilot gets of a strike, and it is exact: the pilot counts them, knob or no knob. With TF2_GUARD set, from the first
# third strike on (two may be chance, and the answer kept for the second ask is what they cost) a camera frame goes
# unread when reading it would take the window past TF2_GUARD_KEEP of the least a struck window had spent (never two
# frames running, and a zoom that was asked for is read), and no second zoom is asked for in one window: MEASURED the
# same night on six taped flights with the detectors really run, 16 of the 24 heaviest windows were one camera frame
# and two zooms (three detector calls of 45 ms each against one in an ordinary window). From the tenth strike every
# other frame goes unread; from the thirteenth none is read and no zoom is asked for, because what is reported by
# then is kept only if the fifteenth never comes. On a host where no decision is struck it changes nothing.
GUARD, GUARD_KEEP, GUARD_FROM, GUARD_HALF, GUARD_BLIND = (int(_knob('TF2_GUARD', 0)), _knob('TF2_GUARD_KEEP', 0.85), 3, 10, 13)
# People the colour detector sees faintly, again and again, and never tracks (MEASURED 2026-12-06: of the 57 lost
# people with no track near them at the end, 19 had boxes set aside for a score under the bar, one of them twelve
# times in 160 s). With TF2_FAINT_NEED set, that many such boxes within FAINT_SAME_M of each other inside
# FAINT_KEEP_S make a weak track, and a weak track is visited by the champion's own rules only when nothing surer
# is left to do. 'faint_would' counts the places where three would, knob or no knob.
FAINT_NEED, FAINT_WOULD, FAINT_SAME_M, FAINT_KEEP_S = (int(_knob('TF2_FAINT_NEED', 0)), 3, 2.5, 120.0)
UNDER_PHASE, UNDER_PHASE_T0, UNDER_PHASE_T1 = (True, _knob('TF2_UNDER_T0', 80.0), _knob('TF2_UNDER_T1', 110.0))
UNDER_PHASE_OPEN_LEFT, UNDER_BUDGET_S = (_knob('TF2_UNDER_OPEN_LEFT', 0.25), _knob('TF2_UNDER_BUDGET', 60.0))
COMPANION_RULE = True
COMPANION_SCORE, COMPANION_MIN_M, COMPANION_MAX_M = (0.5, 0.5, 2.6)
COMPANION_PIN_M, COMPANION_WALK_M, COMPANION_S = (0.6, 8.0, 25.0)
WALK_ZONE_M = 16.0
HOLD_REACH_M = 1.0
APART_FRESH_S, APART_STALE_OK_M = (1.0, 5.0)
HOME_GRACE_S = 6.0
POINT_TOL_DEG, TOL_APART_M = (0.45, 5.0)
FLAT_LEAST_DEG, FLAT_FY_TOL, FLAT_MIN_PX = (10.0, 0.22, 14.0)
PAIR_RULE, PAIR_ZONE_M, PAIR_COS = (True, 1.7, 0.5)
STATIC_PAIR_M, STATIC_NEAR_M, STATIC_ALONE_M = (1.5, 2.8, 1.6)
WALK_MPS = 1.6
SAME_BODY_M = 0.7
HOME_BOX_SCORE = 0.3
NEAR_HOME_RULE = True
NEAR_HOME_M, NEAR_HOME_FAR_M, NEAR_HOME_APART_M, NEAR_HOME_S = (3.0, 5.0, 3.0, 6.0)
HOMECHECK_S = 4.0
VERIFY_AFTER_LASER = True
VERIFY_SCORE, VERIFY_TRIES, VERIFY_S, VERIFY_SIZE = (0.5, 2, 6.0, 1.25)
VERIFY_IN = ((0.15, 0.85), (0.1, 0.9))
BEAST_RIVAL_SCORE, BEAST_RIVAL_IOU = (0.25, 0.3)
LASER_ALWAYS = True
ALLOW_ZZ = True
ALLOW_TT = False
SHADE_REL = 0.6
THERMAL_CLEAR_PIX_M = 0.045
TSPIN_DPS, TSPIN_TILT_DEG, TSPIN_S = (60.0, -35.0, 7.0)
TSPIN_NEED = 8
SCAN_PIX_M = 0.03
SCAN_KEEP_ZOOMS = 26
SCAN_AIM_S, SCAN_GIVE_UP_S = (0.2, 4.0)
SNAP_M = 2.5
UNDER_CROWN_M = 2.2
SAME_M = 2.0
SAME_REPORTED_M = 1.8
OWN_M = 1.5
JUNK_N, JUNK_SCORE = (1, 0.6)
APART_IOU = 0.1
APART_M = 3.0
SHAPE_RATIO, SHAPE_N, SHAPE_SURE = (1.5, 3, 0.6)
EMPTY_WAIT_N = 3
BLANK_WAIT = True
GHOST_NEAR_M, GHOST_N = (3.5, 5)
VIEW_M = (10.5, 9.5, 11.5, 13.0, 16.0)
VIEW_BEST_M = 10.5
VIEW_STOP_M = 11.8
VIEW_MIN_M, VIEW_MAX_M = (8.5, 11.8)
AIM_TOL_DEG = 3.0
CONFIRM_GIVE_UP_S = 30.0
STAY_S = 12.0
LASER_AGREE_M = 2.0
DOCK_KEEP_M = 7.0
CROWN_INSIDE_M = 1.0
LOOKS_AGREE_M = 1.0
ZOOMS_PER_VISIT = 4
HARD_EDGE_M, HARD_CROWN_M = (2.0, 1.6)
HORIZON_S = 200.0
BODY_TOP_M = 1.9
SEEN_TOP_M = 1.5
PIN_NEAR_M = 3.5
MATE_AGAIN_M = 2.0
SHADOW_MOVE_M = 3.0
SHADOW_SAME_M = 1.0
STATIC_SAME_M = 1.5
SHADOW_NEED = 2
UNPROVEN_WAIT_S = 10.0
VISIT_ALL_S = 45.0
UNPROVEN_WAIT_M = 8.0
TSPIN_TILTS = (-25.0, -35.0, -45.0, -55.0, -65.0)
STOP_MIN_CELLS = 30
LATE_LOOK_S = 9.0
T_BODY_MIN_M = 0.6
BODY_MIN_M = 0.72
WIDE_WEAK_SCORE = 0.4
GLANCE_MAX_M, GLANCE_MIN_M, GLANCE_GIVE_UP_S, GLANCE_KEEP_ZOOMS = (40.0, 6.0, 5.0, 14)
GLANCE_SKIP_SCORE = 0.6
GLANCE_MAX = 2
SCAN_REPLAN_S = 4.0
RESPIN_MAX = 4
FAR_VIEW_M = (25.0, 30.0)
FLAT_LOOK_DEG = float(os.environ.get('TF_FLAT_LOOK_DEG', '28'))
FLAT_LAST_DEG = 18.0
PROBE_TOL_DEG, PROBE_AIM_S, PROBE_AGREE_M, PROBE_GIVE_UP_S, PROBE_NEAR_M = (0.8, 1.1, 0.45, 8.0, 3.5)
HOME_BASE_S, HOME_S_PER_M = (20.0, 0.25)
STAY_OUT = True
LATE_VISIT_S, LATE_MPS, LATE_SPARE_S = (7.0, 3.5, 1.5)
GIVE_UP_LANDING, END_SPARE_S = (True, 3.0)
RESERVE_S = 28.0
MAX_REPORTS = 20
BEAST_RULE = True
BEAST_FROM_S = 1000000000.0
BEAST_LOOKS = False
BEAST_FREE = True
BEAST_FREE_SCORE, BEAST_FREE_PX = (0.65, 32.0)
BEAST_FREE_DOWN_DEG, BEAST_FREE_RANGE_M = (25.0, 18.0)
BEAST_FREE_EDGE_M = 2.0
BEAST_FREE_MOST = 6
BEAST_PROOF_M, BEAST_PROOF_S = (1.5, 20.0)
BEAST_MID_M = 0.35
BEAST_END_S = 10.0
BEAST_HERE_NEED_S = 5.5
BEAST_SEE_SCORE, BEAST_SEE_PX = (0.5, 14.0)
BEAST_SAME_M = 3.0
BEAST_EDGE_IN_M = 1.0
BEAST_REPORT_EDGE_M = 1.5
BEAST_REPORT_SCORE, BEAST_STEADY_SCORE, BEAST_REPORT_PX = (0.7, 0.6, 30.0)
BEAST_VIEW_M = (11.0, 13.0, 9.0, 15.0)
BEAST_HERE_M = (7.0, 20.0)
BEAST_LOOK_S, BEAST_FLY_S = (9.0, 25.0)
BEAST_TRIES, BEAST_FAILS, BEAST_BLANK_N = (2, 3, 4)
BEAST_PAIR_M, BEAST_RISE_M = (0.45, 0.04)
BEAST_LOW_M, BEAST_HIGH_M = (0.05, 1.4)
BEAST_MARKS = (0.35, 0.65)
BEAST_PUSH_M = 0.2
BEAST_APART_M = 20.0
BEAST_FRESH_S, BEAST_HERE_S = (20.0, 30.0)
BEAST_STEEP_M, BEAST_STEEP = (0.85, 0.5)
BEAST_MARKS_LOW = (0.5, 0.8)
BEAST_FIRST_M = 6.0
BEAST_AIM_PX = 160.0
POS, HEAD, TILT, TIME_LEFT = (slice(0, 3), 3, 8, 9)
LASER_RANGE, LASER_POINT, LASER_STATUS = (14, slice(15, 18), 18)
GROUND_D, GROUND_OK, EDGE_D, PHASE, FRAME_AGE, ZOOM_LENS, ZOOM_AGE, ZOOMS_LEFT = (19, 20, 21, 23, 25, 28, 29, 30)
DOCKED, TAKING_OFF, FLYING = (0, 1, 2)
CAMERA_FEED, I_THERMAL, I_NIGHT, I_NVISION = (24, 5, 6, 7)
I_TURN, I_GIMBAL, I_ZOOM, I_LENS, I_ZCX, I_ZCY, I_ZW, I_ZH = (3, 4, 8, 9, 10, 11, 12, 13)
I_REPORT, I_CLASS, I_IMAGE, I_CX, I_CY, I_W, I_H = (14, 15, 16, 17, 18, 19, 20)
I_TAKE_OFF, I_RETURN, I_EAST, I_NORTH = (21, 22, 24, 25)
SITE_FENCE_COUNT, SITE_FENCE, SITE_CROWN_COUNT, SITE_CROWNS = (0, 1, 258, 259)

def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0

def shape_of(w, h):
    return 'wide' if w > SHAPE_RATIO * h else 'tall' if h > SHAPE_RATIO * w else None

def box_iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-09)

def inside(poly, pts):
    a, b = (poly, np.roll(poly, -1, axis=0))
    x, y = (pts[:, :1], pts[:, 1:])
    with np.errstate(divide='ignore', invalid='ignore'):
        cross = ((a[:, 1] > y) != (b[:, 1] > y)) & (x < a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1]))
    return cross.sum(axis=1) % 2 == 1

def edge_distance(poly, pts):
    ab = np.roll(poly, -1, axis=0) - poly
    rel = pts[:, None, :] - poly[None, :, :]
    t = np.clip((rel * ab).sum(axis=2) / (ab * ab).sum(axis=1), 0.0, 1.0)
    return np.min(np.linalg.norm(rel - t[..., None] * ab, axis=2), axis=1)

def disk(r_cells):
    k = int(math.ceil(r_cells))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    return xx * xx + yy * yy <= r_cells * r_cells

class Detector:

    def __init__(self, path):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = 2
        o.inter_op_num_threads = 1
        o.add_session_config_entry('session.intra_op.allow_spinning', '0')
        path = Path(path)
        self.fast = ort.InferenceSession(str(path.with_name(path.stem + '_fast.onnx')), o, providers=['CPUExecutionProvider'])
        with np.load(path.with_name(path.stem + '_heads.npz')) as z:
            self.heads = {h: (z[h + '_w3'].reshape(z[h + '_w3'].shape[0], -1), z[h + '_b3'], z[h + '_w1'], z[h + '_b1']) for h in ('size', 'offset')}

    def __call__(self, image, thr, k=40, stride=4):
        x = np.ascontiguousarray(np.asarray(image, np.float32).transpose(2, 0, 1)[None]) - 0.5
        heat, feat = self.fast.run(None, {'image': x})
        heat, feat = (heat[0], feat[0])
        prob = 1.0 / (1.0 + np.exp(-np.clip(heat, -60, 60)))
        padded = np.pad(prob, ((0, 0), (1, 1), (1, 1)))
        c, h, w = prob.shape
        pooled = np.max(np.stack([padded[:, dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)]), axis=0)
        peaks = np.where(pooled == prob, prob, 0.0).reshape(-1)
        order = np.argpartition(-peaks, min(k, peaks.size - 1))[:k]
        order = order[peaks[order] >= thr]
        order = order[np.argsort(-peaks[order])]
        cls, pix = (order // (h * w), order % (h * w))
        ys, xs = (pix // w, pix % w)
        fp = np.pad(feat, ((0, 0), (1, 1), (1, 1)))
        patches = np.stack([fp[:, y:y + 3, x:x + 3].reshape(-1) for y, x in zip(ys, xs)]) if len(pix) else np.zeros((0, feat.shape[0] * 9), np.float32)
        out = {}
        for name, (w3, b3, w1, b1) in self.heads.items():
            out[name] = np.maximum(patches @ w3.T + b3, 0.0) @ w1.T + b1
        size, off = (out['size'], out['offset'])
        cx, cy = ((xs + off[:, 0]) * stride, (ys + off[:, 1]) * stride)
        bw, bh = (np.exp(size[:, 0]), np.exp(size[:, 1]))
        return (np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1), peaks[order], cls)

# ---- u145L report-head features: analysis/loc/feats.py features(), verbatim ----
LOC_H, LOC_W = (512.0, 640.0)
LOC_FEATS_N = 41  # = len(analysis/loc/feats.py FEATS)


def loc_features(m):
    """m: one attempt dict (dataset meta / the agent's own values). Returns (vector, ray unit vector u (2,), spot (2,))."""
    eye = np.asarray(m['cam'][0], float); fwd = np.asarray(m['cam'][1], float)
    x0, y0, x1, y1 = (float(v) for v in m['box'])
    s1, s2 = np.asarray(m['s1'], float), np.asarray(m['s2'], float)
    body = np.asarray(m['body'], float) if m.get('body') is not None else 0.5 * (s1 + s2)
    spot = np.asarray(m['spot'][:2], float) if m.get('spot') is not None else body[:2]
    u = spot - eye[:2]; rs = float(np.linalg.norm(u)); u = u / max(rs, 1e-6)
    g = m.get('foot_ground')
    foot = m.get('foot')
    has_foot = foot is not None and g is not None
    gz = float(g) if has_foot else float(body[2]) - 0.8
    rf = float((np.asarray(foot[:2], float) - eye[:2]) @ u) if has_foot else rs
    bh, bw = y1 - y0, x1 - x0
    focal = float(m.get('focal') or 400.0)
    rbody = float(np.linalg.norm(body - eye))
    cs, cf, ct = m.get('crown_spot'), m.get('crown_foot'), m.get('crown_trxy')
    cr_r = float(ct[2]) if ct else 0.0
    def ring(c):
        return float(c[3]) / max(float(c[2]), 0.5) if c else 9.0
    h1, h2 = m.get('h1'), m.get('h2')
    v = [eye[2] - gz, float(-fwd[2]), x0 / LOC_W, y0 / LOC_H, x1 / LOC_W, y1 / LOC_H, bh / LOC_H, bw / LOC_W, bh / max(bw, 1.0), float(m.get('score') or 0),
         float(np.linalg.norm(s1 - eye)), float(np.linalg.norm(s2 - eye)), rs, rbody, rf, rf - rs,
         bh * rbody / focal, bh * max(rf, 0.5) / focal, float(s1[2]) - gz, float(s2[2]) - gz, float(body[2]) - gz,
         float(m['m1']), float(m['m2']), float(m.get('across') or 0), float(m.get('rise') or 0),
         float(bool(m.get('near'))), float(bool(m.get('steep'))), float(bool(m.get('tall'))),
         float(h1) if h1 is not None else 0.0, float(h2) if h2 is not None else 0.0, float(h1 is not None),
         ring(cs), ring(cf), ring(ct), cr_r, float(ring(cs) < 1.0), float(bool(m.get('under'))), float(bool(m.get('night'))),
         float(bool(m.get('low'))), float(bool(m.get('far'))), float(has_foot)]
    return np.asarray(v, np.float32), u, spot



class Det4:

    def __init__(self, path):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = 2
        o.inter_op_num_threads = 1
        o.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self.s = ort.InferenceSession(str(path), o, providers=['CPUExecutionProvider'])

    def __call__(self, image, thr, k=40, stride=4):
        x = np.asarray(image, np.float32)
        if x.ndim == 2:
            x = x[..., None]
        heat, size, off = self.s.run(None, {'image': np.ascontiguousarray(x.transpose(2, 0, 1)[None]) - 0.5})
        prob = 1.0 / (1.0 + np.exp(-np.clip(heat[0], -60, 60)))
        c, h, w = prob.shape
        pad = np.pad(prob, ((0, 0), (1, 1), (1, 1)))
        pooled = np.max(np.stack([pad[:, dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)]), axis=0)
        peaks = np.where(pooled == prob, prob, 0.0).reshape(-1)
        order = np.argpartition(-peaks, min(k, peaks.size - 1))[:k]
        order = order[peaks[order] >= thr]
        order = order[np.argsort(-peaks[order])]
        cls, pix = (order // (h * w), order % (h * w))
        cx = (pix % w + off[0][0].reshape(-1)[pix]) * stride
        cy = (pix // w + off[0][1].reshape(-1)[pix]) * stride
        bw, bh = (np.exp(size[0][0].reshape(-1)[pix]), np.exp(size[0][1].reshape(-1)[pix]))
        return [(float(a - e / 2), float(b - d / 2), float(a + e / 2), float(b + d / 2), float(sc), int(cl)) for a, b, e, d, sc, cl in zip(cx, cy, bw, bh, peaks[order], cls)]

class FullDetector:

    def __init__(self, path):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = 2
        o.inter_op_num_threads = 1
        o.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self.s = ort.InferenceSession(str(path), o, providers=['CPUExecutionProvider'])

    def __call__(self, image, thr, k=40, stride=4):
        x = np.asarray(image, np.float32)
        if x.ndim == 2:
            x = x[..., None]
        heat, size, off = self.s.run(None, {'image': np.ascontiguousarray(x.transpose(2, 0, 1)[None]) - 0.5})
        prob = 1.0 / (1.0 + np.exp(-np.clip(heat[0][0], -60, 60)))
        h, w = prob.shape
        pad = np.pad(prob, 1)
        pooled = np.max(np.stack([pad[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)]), axis=0)
        peaks = np.where(pooled == prob, prob, 0.0).reshape(-1)
        order = np.argpartition(-peaks, min(k, peaks.size - 1))[:k]
        order = order[peaks[order] >= thr]
        ys, xs = (order // w, order % w)
        cx = (xs + off[0][0].reshape(-1)[order]) * stride
        cy = (ys + off[0][1].reshape(-1)[order]) * stride
        bw, bh = (np.exp(size[0][0].reshape(-1)[order]), np.exp(size[0][1].reshape(-1)[order]))
        return [(float(a - c / 2), float(b - d / 2), float(a + c / 2), float(b + d / 2), float(sc)) for a, b, c, d, sc in zip(cx, cy, bw, bh, peaks[order])]

class Areas:

    def __init__(self, path):
        self.data = np.load(path, allow_pickle=False)
        self.names = [str(x) for x in self.data['names']]
        self.crowns = [self.data[f'c{k}'].astype(np.int64) for k in range(len(self.names))]
        self.keys = [np.sort(self.key(c[:, 0], c[:, 1], c[:, 2])) for c in self.crowns]

    @staticmethod
    def key(x, y, r):
        return np.asarray(x, np.int64) + (1 << 20) << 42 | np.asarray(y, np.int64) + (1 << 20) << 20 | np.asarray(r, np.int64)

    def has(self, k, x, y, r):
        keys = self.keys[k]
        kk = self.key(x, y, r)
        pos = np.minimum(np.searchsorted(keys, kk), len(keys) - 1)
        return keys[pos] == kk

    def recognise(self, circles):
        n = len(circles)
        if n < 2:
            return None
        order = np.argsort(circles[:, 2])
        pick = list(dict.fromkeys(list(order[-4:][::-1]) + list(order[:4])))
        best = None
        for i, a in enumerate(pick):
            for b in pick[i + 1:]:
                d = circles[b, :2] - circles[a, :2]
                for k, c in enumerate(self.crowns):
                    if not len(c):
                        continue
                    same = c[c[:, 2] == circles[a, 2]]
                    if not len(same):
                        continue
                    ok = self.has(k, same[:, 0] + d[0], same[:, 1] + d[1], circles[b, 2])
                    for row in same[ok]:
                        T = row[:2] - circles[a, :2]
                        hits = int(self.has(k, T[0] + circles[:, 0], T[1] + circles[:, 1], circles[:, 2]).sum())
                        if best is None or hits > best[3]:
                            best = (k, int(T[0]), int(T[1]), hits, n)
                if best is not None and (best[3] >= 3 or best[3] == n):
                    return best
        return best

    def grid(self, k):
        g = np.asarray(self.data[f'g{k}'], np.float64)
        bad = g >= 65535
        if bad.any():
            g[bad] = np.nan
            fill = np.nanmedian(g)
            for r in range(g.shape[0]):
                row = g[r]
                ok = ~np.isnan(row)
                if ok.any():
                    row[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), row[ok])
                else:
                    row[:] = fill
        H = (g[::-1, :].T / 100.0).copy()
        return (H, np.array([-g.shape[1] / 2.0 + 0.5, -g.shape[0] / 2.0 + 0.5]))

class Maps:

    def __init__(self, edge, crowns):
        self.edge, self.crowns = (edge, crowns)
        self.low = edge.min(0) - 3.0
        n = np.ceil((edge.max(0) + 3.0 - self.low) / GRID_M).astype(int) + 1
        self.shape = (int(n[0]), int(n[1]))
        xs, ys = np.meshgrid(self.low[0] + GRID_M * np.arange(n[0]), self.low[1] + GRID_M * np.arange(n[1]), indexing='ij')
        self.xy = np.stack([xs, ys], -1)
        pts = self.xy.reshape(-1, 2)
        ins = inside(edge, pts)
        ed = np.where(ins, edge_distance(edge, pts), -1.0)
        crown_gap = np.full(len(pts), np.inf)
        for e, n_, r in crowns:
            crown_gap = np.minimum(crown_gap, np.hypot(pts[:, 0] - e, pts[:, 1] - n_) - r)
        self.inside = ins.reshape(self.shape)
        self.edge_abs = edge_distance(edge, pts).reshape(self.shape)
        self.edge_d = ed.reshape(self.shape)
        self.crown_gap = crown_gap.reshape(self.shape)
        self.flyable = (self.edge_d >= EDGE_CLEAR_M) & (self.crown_gap >= CROWN_CLEAR_M)
        self.hard = (self.edge_d >= HARD_EDGE_M) & (self.crown_gap >= HARD_CROWN_M)
        at_dock = np.hypot(self.xy[..., 0], self.xy[..., 1]) <= 1.5
        self.flyable |= at_dock
        self.hard |= at_dock
        self.can_hold = (self.edge_d >= 0.8) & (self.crown_gap >= 0.0)
        self.scored = self.inside & (self.crown_gap >= 0.0)
        self.cleared = ~self.can_hold
        self.covered = ~self.scored
        d = np.hypot(self.xy[..., 0], self.xy[..., 1])
        self.cleared |= d <= DOCK_CLEARED_M
        self.people = []
        self.people_g = []
        self.shaded = np.zeros(self.shape, bool)
        self.failed = np.zeros(self.shape, bool)
        self.lum = np.full(self.shape, np.inf)
        self.ground = np.full(self.shape, UNKNOWN_RISE_M)
        self.version = 0
        self._allowed = None
        self.safe_k = disk(SAFE_R_M / GRID_M)
        self.person_k = disk(PERSON_CLEAR_M / GRID_M)
        self.home_d = self.spread(self.flyable, self.cell(np.zeros(2)))
        self.home_dp = None

    def plausible(self, xy):
        c = self.cell(xy)
        return (bool(self.inside[c]) or self.edge_abs[c] <= 1.0) and (LOW_LOOK or self.crown_gap[c] >= -CROWN_INSIDE_M) and (float(np.hypot(xy[0], xy[1])) >= DOCK_KEEP_M)

    def stand_spot(self, xy):
        if self.plausible(xy):
            return np.asarray(xy, float)
        ok = self.inside & (self.edge_d >= 1.0) & (self.crown_gap >= 0.3)
        ok &= np.hypot(self.xy[..., 0], self.xy[..., 1]) >= DOCK_KEEP_M + 0.5
        d = np.where(ok, np.hypot(self.xy[..., 0] - xy[0], self.xy[..., 1] - xy[1]), np.inf)
        k = np.unravel_index(int(np.argmin(d)), d.shape)
        return self.xy[k].copy() if d[k] <= SNAP_M else None

    def cell(self, p):
        i, j = np.round((np.asarray(p, float) - self.low) / GRID_M).astype(int)
        return (int(np.clip(i, 0, self.shape[0] - 1)), int(np.clip(j, 0, self.shape[1] - 1)))

    def point(self, c):
        return self.low + GRID_M * np.asarray(c, float)

    def keep_off(self):
        gap = CRUISE_M - 0.3 - self.ground - PERSON_TOP_M
        r = np.sqrt(np.maximum(SAFE_R_M ** 2 - np.maximum(gap, 0.0) ** 2, 0.0))
        return np.where(r > 0, r + BODY_M, 0.0)

    def person_reach(self, xy, ground):
        # How far a transit at cruise keeps from this person when his own fix gives his ground: the band's own
        # rounding (a radius of lo to lo + 1 keeps lo + 1 cells), on the higher of his ground and the map's.
        if ground is None or not math.isfinite(float(ground)):
            return 0.0
        gap = CRUISE_M - 0.3 - max(float(ground), float(self.ground[self.cell(xy)])) - PERSON_TOP_M
        r = math.sqrt(max(SAFE_R_M ** 2 - max(gap, 0.0) ** 2, 0.0))
        if r <= 0.0:
            return 0.0
        return (math.floor(r + BODY_M - 0.5) + 1.5) * GRID_M

    def allowed(self):
        if self._allowed is None:
            r = self.keep_off()
            danger = np.zeros(self.shape, bool)
            unseen = ~self.cleared
            ppl = np.zeros(self.shape, bool)
            for x, y in self.people:
                ppl[self.cell((x, y))] = True
            for lo in np.arange(0.5, 8.0, 1.0):
                band = (r >= lo) & (r < lo + 1.0)
                if not band.any():
                    continue
                k = disk((lo + 1.0) / GRID_M)
                for src in (unseen & band, ppl & band, self.inside & (self.crown_gap < 0.0) & band):
                    if src.any():
                        danger |= binary_dilation(src, structure=k)
            if KEEP_OFF_FIX:
                for (x, y), g in zip(self.people, self.people_g):
                    reach = self.person_reach((x, y), g)
                    if reach > 0.0:
                        p = self.point(self.cell((x, y)))
                        danger |= np.hypot(self.xy[..., 0] - p[0], self.xy[..., 1] - p[1]) <= reach
            self._allowed = self.flyable & ~danger
        return self._allowed

    def set_ground(self, plane, ok):
        g = plane[0] + plane[1] * self.xy[..., 0] + plane[2] * self.xy[..., 1]
        g = g if ok else np.maximum(g, UNKNOWN_RISE_M)
        if float(np.max(np.abs(g - self.ground))) < 0.15:
            return
        self.ground = g
        self.home_dp = None
        self.changed()

    def changed(self):
        self._allowed = None
        self.version += 1

    def holds(self, p):
        return bool(self.allowed()[self.cell(p)])

    def line_free(self, a, b, mask=None, skip=0.0):
        mask = self.allowed() if mask is None else mask
        a, b = (np.asarray(a, float), np.asarray(b, float))
        n = max(2, int(np.hypot(*b - a) / 0.5) + 2)
        for p in np.linspace(a, b, n):
            if skip and np.hypot(*p - a) < skip:
                continue
            if not mask[self.cell(p)]:
                return False
        return True

    def path(self, a, b, mask=None):
        mask = self.allowed() if mask is None else mask
        a, b = (np.asarray(a, float), np.asarray(b, float))
        if self.line_free(a, b, mask, skip=1.5):
            return [b]
        start, goal = (self.cell(a), self.cell(b))
        if not mask[goal]:
            return None
        if not mask[start]:
            cells = np.argwhere(mask)
            if not len(cells):
                return None
            start = tuple((int(v) for v in cells[np.argmin(np.hypot(*(cells - np.array(start)).T))]))
        best, came, todo = ({start: 0.0}, {}, [(0.0, start)])
        while todo:
            _, c = heapq.heappop(todo)
            if c == goal:
                break
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if not di and (not dj):
                        continue
                    n = (c[0] + di, c[1] + dj)
                    if not (0 <= n[0] < self.shape[0] and 0 <= n[1] < self.shape[1]) or not mask[n]:
                        continue
                    g = best[c] + (1.4142 if di and dj else 1.0)
                    if g < best.get(n, math.inf):
                        best[n], came[n] = (g, c)
                        heapq.heappush(todo, (g + math.hypot(goal[0] - n[0], goal[1] - n[1]), n))
        if goal not in best:
            return None
        cells = [goal]
        while cells[-1] != start:
            cells.append(came[cells[-1]])
        pts = [self.point(c) for c in cells[::-1]] + [b]
        out, here, k = ([], a, 0)
        while k < len(pts) - 1:
            far = k + 1
            for m in range(len(pts) - 1, k, -1):
                if self.line_free(here, pts[m], mask, skip=1.5 if not out else 0.0):
                    far = m
                    break
            out.append(pts[far])
            here = pts[far]
            k = far
        return out

    def reach(self, a):
        key = (self.cell(a), self.version)
        if getattr(self, '_reach_key', None) == key:
            return self._reach
        self._reach_key, self._reach = (key, self._reach_calc(a))
        return self._reach

    def _reach_calc(self, a):
        return self.spread(self.allowed(), self.cell(a))

    def spread(self, mask, start):
        dist = np.full(self.shape, np.inf)
        if not mask[start]:
            cells = np.argwhere(mask)
            if not len(cells):
                return dist
            start = tuple((int(v) for v in cells[np.argmin(np.hypot(*(cells - np.array(start)).T))]))
        dist[start] = 0.0
        todo = [(0.0, start)]
        while todo:
            d, c = heapq.heappop(todo)
            if d > dist[c]:
                continue
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if not di and (not dj):
                        continue
                    n = (c[0] + di, c[1] + dj)
                    if 0 <= n[0] < self.shape[0] and 0 <= n[1] < self.shape[1] and mask[n]:
                        nd = d + (1.4142 if di and dj else 1.0) * GRID_M
                        if nd < dist[n]:
                            dist[n] = nd
                            heapq.heappush(todo, (nd, n))
        return dist

class DroneFlightController:

    def __init__(self):
        self.loc_sess = None  # u145L2: report head, loaded and warmed here (audit e), never inside a timed act
        if LOC_HEAD and (HERE / 'tf2_loc_head.onnx').exists():
            try:  # u145L3 (audit_u145L MED): a failed load or warm-up leaves loc_sess None = the king's reported point
                import onnxruntime as ort
                o_ = ort.SessionOptions()
                o_.intra_op_num_threads, o_.inter_op_num_threads = (1, 1)
                self.loc_sess = ort.InferenceSession(str(HERE / 'tf2_loc_head.onnx'), o_, providers=['CPUExecutionProvider'])
                self.loc_sess.run(['along', 'occ'], {'img': np.zeros((1, 1, 96, 96), np.float32), 'x': np.zeros((1, LOC_FEATS_N), np.float32)})
            except Exception:
                self.loc_sess = None
        self.box_sess = None  # u145S: box head (always replace), loaded and warmed here; a failed load = u145L3
        if LOC_HEAD and BOX_HEAD and (HERE / 'tf2_box_head.onnx').exists():
            try:
                import onnxruntime as ort
                o_ = ort.SessionOptions()
                o_.intra_op_num_threads, o_.inter_op_num_threads = (1, 1)
                self.box_sess = ort.InferenceSession(str(HERE / 'tf2_box_head.onnx'), o_, providers=['CPUExecutionProvider'])
                self.box_sess.run(['box', 'pbad'], {'crop': np.zeros((1, 96, 96), np.float32), 'x': np.zeros((1, 14), np.float32), 'db': np.array([[0.1, 0.1, 0.9, 0.9]], np.float32)})
            except Exception:
                self.box_sess = None
        self.det = Det4(HERE / 'tf2_colour.onnx')
        self.det(np.zeros((480, 640, 3), np.float32), 0.9)
        self.det_day = self.det
        self.det_night = Det4(HERE / 'tf2_colour_night.onnx') if (HERE / 'tf2_colour_night.onnx').exists() else None
        if self.det_night is not None:
            self.det_night(np.zeros((480, 640, 3), np.float32), 0.9)
        self.tdet = Det4(HERE / 'tf2_thermal.onnx') if (HERE / 'tf2_thermal.onnx').exists() else FullDetector(HERE / 'thermal_day.onnx')
        self.field = None
        self.tdet(np.zeros((512, 640, 1), np.float32), 0.9)
        self.tdet_day = self.tdet
        self.tdet_night = Det4(HERE / 'tf2_thermal_night.onnx') if (HERE / 'tf2_thermal_night.onnx').exists() else None
        if self.tdet_night is not None:
            self.tdet_night(np.zeros((512, 640, 1), np.float32), 0.9)
        self.tdet2 = None
        if TREE_DET and (HERE / 'tf2_thermal_trees.onnx').exists():
            self.tdet2 = Det4(HERE / 'tf2_thermal_trees.onnx')
            self.tdet2(np.zeros((512, 640, 1), np.float32), 0.9)
        self.reset()

    def reset(self):
        if getattr(self, 'det_day', None) is not None:
            self.det = self.det_day
        if getattr(self, 'tdet_day', None) is not None:
            self.tdet = self.tdet_day
        self.maps = None
        self.seen_all = {}
        self.night, self.light, self.feed_t, self.wide_seen, self.frames = (None, [], None, None, [])
        self.under, self.under_seen, self.under_from, self.under_rate, self.under_core, self.stop_rate = (None, None, [], 0.0, None, 0.0)
        self.under_round = 0
        self.faults = 0
        self.under_q, self.under_crown, self.under_w = (None, None, None)
        self.companion_next = None
        self.eye_next = None
        self.held = np.zeros(ACTION_DIM, np.float32)
        self.hist, self.ground, self.plane, self.plane_ok = ([], [], np.zeros(3), False)
        self.hmap = None
        self.areas, self.area, self.cover_field = (None, None, True)
        self.gcells, self.locate_job, self.locate_last, self.located, self.loc_errs, self.loc_grids, self.loc_off = ({}, None, 0, False, [], {}, False)
        self.tracks = []
        self.mode, self.goal, self.leg, self.spin_left, self.target = ('takeoff', None, None, 0, None)
        self.last_age, self.last_zoom_age, self.zoom_wait, self.last_zoom_lens = (None, None, None, 0)
        self.pending, self.reports = (None, 0)
        self.p1_pts, self.p1_hold = ([], False)  # u145T: every pressed (or withheld) point; a withheld press keeps the button state of a press
        self.truth = None
        self.lframes, self.loc_log = ([], [])  # u145L
        self.bench_debug = {'loc': self.loc_log} if LOC_HEAD else None
        self.log = []
        self.cands = []
        self.cam_now, self.tree_n = (None, 0)
        self.counts = {'second_would': 0, 'second_asked': 0, 'second_used': 0, 'down_would': 0, 'foot_would': 0, 'height_would': 0, 'fromfix_would': 0, 'lapse_would': 0, 'tallfar_would': 0, 'floor_would': 0, 'faint_would': 0, 'tallpick_would': 0, 'heldrep_would': 0, 'agree_would': 0, 'partfoot_would': 0}
        self.drops = []
        self.last_lp = None
        self._ground_set = False
        self._asked, self._answer = (None, None)
        self.gv = {'n': 0, 'win': -1, 'used': 0.0, 'last': 0.0, 'began': 0.0, 'lim': None, 'cost': {}, 'read': None, 'passed': False, 'strikes': 0, 'unread': 0, 'zread': -2, 'zask': -2}
        self.wide_due = None
        self.kinds, self.bright, self.tspin, self.stops = ([], 0.0, None, [])
        self.scan, self.scan_done, self.zooms_left, self.scan_from = (None, None, 80, [])
        self.spin_at = np.zeros(2)
        self.respins, self.scan_since = (0, None)
        self.glance = None
        self.sizes, self.last_size = ([], None)
        self.late_key, self.spent, self.last_t = (None, {}, None)
        self.dets, self.shadow, self.next_id, self.hints = ([], None, 0, [])
        self.small = []
        self.faints = []
        self.apart = set()
        self.promise, self.promise_next, self.promise_live = (None, None, False)
        self.leg_ids, self.tspin_tilt = (set(), TSPIN_TILT_DEG)
        self._idle, self.time_left, self.bar_at = (None, HORIZON_S, 0.0)
        self.beasts, self.next_beast, self.btarget, self._beast_key, self._beast_job = ([], 0, None, None, None)
        self.det_seq, self.det_last_kind = (0, None)
        self.free_beast, self.free_n = (None, 0)

    def camera_at(self, t):
        hist = self.hist
        later = next((k for k in range(len(hist)) if hist[k][0] >= t), len(hist) - 1)
        a, b = (hist[max(later - 1, 0)], hist[later])
        w = min(max((t - a[0]) / max(b[0] - a[0], 1e-06), 0.0), 1.0)
        pos = a[1] + w * (b[1] - a[1])
        head = a[2] + w * wrap(b[2] - a[2])
        tilt = a[3] + w * (b[3] - a[3])
        hd = math.radians(head)
        hv = np.array([math.sin(hd), math.cos(hd), 0.0])
        eye = pos + CAMERA_FORWARD_M * hv
        eye[2] -= CAMERA_BELOW_M
        tr = math.radians(tilt)
        f = math.cos(tr) * hv + math.sin(tr) * np.array([0, 0, 1.0])
        up = -math.sin(tr) * hv + math.cos(tr) * np.array([0, 0, 1.0])
        return (eye, f, up, np.cross(f, up))

    @staticmethod
    def pixel_ray(cam, u, v, focal=WIDE_F, cu=320.0, cv=240.0):
        eye, f, up, right = cam
        r = f + (u - cu) / focal * right - (v - cv) / focal * up
        return r / np.linalg.norm(r)

    @staticmethod
    def project(cam, p, focal=WIDE_F, cu=320.0, cv=240.0):
        eye, f, up, right = cam
        d = np.asarray(p, float) - eye
        z = float(d @ f)
        if z < 0.5:
            return None
        return (cu + focal * float(d @ right) / z, cv - focal * float(d @ up) / z)

    @staticmethod
    def at_home(o, t):
        o['home_t'] = max(float(o.get('home_t', -1000000000.0)), float(t))
        o['home_ts'] = (o.get('home_ts', []) + [float(t)])[-60:]

    def box_holds(self, cam, box, point, focal=WIDE_F, cv=240.0, flat=False, fy0=None, loose=False):
        x0, y0, x1, y1 = box[:4]
        uv = self.project(cam, point, focal=focal, cv=cv)
        tol = float(focal) * math.tan(math.radians(POINT_TOL_DEG)) if loose else 0.0
        if uv is None or not (x0 - tol <= uv[0] <= x1 + tol and y0 - tol <= uv[1] <= y1 + tol):
            return False
        ray = self.pixel_ray(cam, *self.foot(x0, y0, x1, y1), focal=focal, cv=cv)
        if ray[2] > -0.001:
            return False
        g = float(point[2]) - 0.6
        q = cam[0] + (g - float(cam[0][2])) / float(ray[2]) * ray
        down = math.atan2(float(cam[0][2]) - g, max(float(np.hypot(*np.asarray(point[:2], float) - cam[0][:2])), 0.1))
        if down < math.radians(20.0):
            if flat:
                return True
            if fy0 is None or down < math.radians(FLAT_LEAST_DEG) or y1 - y0 < FLAT_MIN_PX:
                return False
            return abs((uv[1] - y0) / max(y1 - y0, 1e-06) - float(fy0)) <= FLAT_FY_TOL
        return float(np.hypot(*q[:2] - np.asarray(point[:2], float))) <= min(1.0 + 0.5 / max(math.tan(down), 0.2), 2.5)

    def pin_owner(self, cam, box, focal=WIDE_F, cv=240.0, t=None, grow=0.0, among=None, flat=False):
        x0, y0, x1, y1 = box[:4]
        gx, gy = (grow * (x1 - x0), grow * (y1 - y0))
        for o in self.tracks:
            if not o['reported'] or o.get('pin_body') is None:
                continue
            if self.box_holds(cam, box, o['pin_body'], focal=focal, cv=cv, flat=flat):
                if among:
                    uv = self.project(cam, o['pin_body'], focal=focal, cv=cv)

                    def fit(b):
                        return math.hypot(((b[0] + b[2]) / 2 - uv[0]) / max(b[2] - b[0], 1.0), (b[1] + AIM_DOWN * (b[3] - b[1]) - uv[1]) / max(b[3] - b[1], 1.0))
                    mine = fit(box)
                    if any((tuple(b[:4]) != tuple(box[:4]) and b[4] >= HOME_BOX_SCORE and (fit(b) < mine) and self.box_holds(cam, b, o['pin_body'], focal=focal, cv=cv, flat=flat) for b in among)):
                        continue
                if t is not None and (not (flat and (not self.box_holds(cam, box, o['pin_body'], focal=focal, cv=cv)))):
                    self.at_home(o, t)
                return o
        return None

    def known_field(self, edge):
        if self.field is None:
            return None
        H, low, step, outline = self.field
        k = len(edge)
        if k != len(outline):
            return None
        best = None
        for sh in range(k):
            d = outline - np.roll(edge, -sh, axis=0)
            off = np.median(d, axis=0)
            spread = float(np.abs(d - off).max())
            if best is None or spread < best[0]:
                best = (spread, off)
        if best[0] > FIELD_MATCH_M:
            return None
        dock = best[1]
        q = (dock - low) / step
        if not (0 <= q[0] < H.shape[0] - 1 and 0 <= q[1] < H.shape[1] - 1):
            return None
        self.hmap = (dock, 0.0)
        return (dock, float(self.ground_at(np.zeros(2))) + DOCK_PAD_M)

    def find_area(self, rows):
        self.area = None
        if len(rows) < 2:
            return
        try:
            if self.areas is None:
                self.areas = Areas(Path(__file__).resolve().parent / AREAS_FILE)
            circles = np.column_stack([np.rint(rows[:, 0] * 100.0), np.rint(rows[:, 1] * 100.0), np.rint(rows[:, 2] * 50.0)]).astype(np.int64)
            got = self.areas.recognise(circles)
            if got is None or got[3] < 2:
                return
            k, de, dn, hits, n = got
            H, low = self.areas.grid(k)
        except Exception:
            return
        dock = np.array([de / 100.0, dn / 100.0])
        q = dock - low
        if not (30.0 <= q[0] < H.shape[0] - 30.0 and 30.0 <= q[1] < H.shape[1] - 30.0):
            return
        self.area = (H, low, dock, 0.0)
        self.area = (H, low, dock, float(self.surveyed(np.zeros(2))) + DOCK_ZERO_M)
        self.log.append(('AREA', self.areas.names[k], round(float(dock[0]), 2), round(float(dock[1]), 2), hits, n))

    def surveyed(self, xy):
        if self.area is None:
            return None
        H, low, dock, z0 = self.area
        xy = np.asarray(xy, float)
        q0, q1 = (xy[..., 0] + dock[0] - low[0], xy[..., 1] + dock[1] - low[1])
        i0 = np.clip(np.floor(q0).astype(int), 0, H.shape[0] - 2)
        i1 = np.clip(np.floor(q1).astype(int), 0, H.shape[1] - 2)
        f0, f1 = (np.clip(q0 - i0, 0.0, 1.0), np.clip(q1 - i1, 0.0, 1.0))
        return H[i0, i1] * (1 - f0) * (1 - f1) + H[i0 + 1, i1] * f0 * (1 - f1) + H[i0, i1 + 1] * (1 - f0) * f1 + H[i0 + 1, i1 + 1] * f0 * f1 - z0

    def ground_at(self, xy):
        xy = np.asarray(xy, float)
        if self.hmap is not None:
            H, low, step, _ = self.field
            dock, z0 = self.hmap
            q0 = (xy[..., 0] + dock[0] - low[0]) / step
            q1 = (xy[..., 1] + dock[1] - low[1]) / step
            i0 = np.clip(np.floor(q0).astype(int), 0, H.shape[0] - 2)
            i1 = np.clip(np.floor(q1).astype(int), 0, H.shape[1] - 2)
            f0, f1 = (np.clip(q0 - i0, 0.0, 1.0), np.clip(q1 - i1, 0.0, 1.0))
            return H[i0, i1] * (1 - f0) * (1 - f1) + H[i0 + 1, i1] * f0 * (1 - f1) + H[i0, i1 + 1] * (1 - f0) * f1 + H[i0 + 1, i1 + 1] * f0 * f1 - z0
        return self.plane[0] + self.plane[1] * xy[..., 0] + self.plane[2] * xy[..., 1]

    def fit_ground(self):
        g = np.asarray(self.ground[-600:], float)
        if len(g) < 5:
            return
        if self.hmap is not None:
            if len(g) < 60 or abs(float(np.median(g[:, 2] - self.ground_at(g[:, :2])))) <= FIELD_DOUBT_M:
                return
            self.hmap, self.plane_ok, self._ground_set = (None, False, False)
        A = np.column_stack([np.ones(len(g)), g[:, 0], g[:, 1]])
        spread = np.ptp(g[:, :2], axis=0)
        lam = np.array([0.0, 1.0 if spread[0] < 8 else 0.001, 1.0 if spread[1] < 8 else 0.001]) * len(g) * 30.0
        coef = np.linalg.solve(A.T @ A + np.diag(lam), A.T @ g[:, 2])
        for _ in range(2):
            keep = np.abs(A @ coef - g[:, 2]) < 0.8
            if keep.sum() < 5:
                break
            coef = np.linalg.solve(A[keep].T @ A[keep] + np.diag(lam), A[keep].T @ g[keep, 2])
        self.plane = coef
        xy = g[:, :2] - g[:, :2].mean(0)
        self.plane_ok = len(g) >= 30 and float(np.linalg.svd(xy, compute_uv=False)[-1] / math.sqrt(len(g))) >= 2.0
        if self.maps is not None and (self.plane_ok or not self._ground_set):
            self._ground_set = True
            self.maps.set_ground(self.plane, self.plane_ok)

    def locate_note(self, x, y, z):
        if self.loc_off or (self.area is not None and (not self.located)):
            return
        k = (int(round(x)), int(round(y)))
        c = self.gcells.get(k)
        if c is None:
            self.gcells[k] = [z, 1]
            if self.located:
                self.loc_errs = (self.loc_errs + [abs(float(self.surveyed(np.array([x, y]))) - z)])[-40:]
        elif c[1] < 20:
            c[0] += z
            c[1] += 1

    def locate_step(self):
        if self.loc_off:
            return
        if self.area is not None:
            if self.located and len(self.loc_errs) >= LOCATE_CHECK_N and (float(np.median(self.loc_errs[-LOCATE_CHECK_N:])) > LOCATE_REVOKE_M):
                self.log.append(('UNLOCATED', round(float(self.hist[-1][0]), 1) if self.hist else 0.0, round(float(np.median(self.loc_errs[-LOCATE_CHECK_N:])), 2)))
                self.area, self.located, self.loc_errs, self.locate_last = (None, False, [], len(self.gcells))
                self.relocate()
            return
        job = self.locate_job
        if job is None:
            n = len(self.gcells)
            if n < LOCATE_MIN_CELLS or n - self.locate_last < LOCATE_MORE_CELLS:
                return
            keys = np.array(list(self.gcells), dtype=np.int64)
            if float(np.max(np.ptp(keys, axis=0))) < LOCATE_SPAN_M:
                return
            try:
                if self.areas is None:
                    self.areas = Areas(Path(__file__).resolve().parent / AREAS_FILE)
            except Exception:
                self.loc_off = True
                return
            pick = keys[np.linspace(0, len(keys) - 1, min(len(keys), LOCATE_CAP)).astype(int)]
            dz = np.array([self.gcells[int(a_), int(b_)][0] / self.gcells[int(a_), int(b_)][1] for a_, b_ in pick], np.float32) + np.float32(DOCK_ZERO_M)
            self.locate_job = {'k': 0, 'rx': pick[:, 0], 'ry': pick[:, 1], 'dz': dz, 'best': (1000000000.0, -1, 0, 0), 'second': 1000000000.0, 'n': n}
            self.locate_last = n
            return
        self.loc_tick = getattr(self, 'loc_tick', 0) + 1
        if self.loc_tick % 3:
            return
        k = job['k']
        H = self.loc_grids.get(k)
        if H is None:
            H = self.loc_grids[k] = np.asarray(self.areas.grid(k)[0], np.float32)
        rx, ry, dz = (job['rx'], job['ry'], job['dz'])
        i0, i1 = (max(30, -int(rx.min())), min(H.shape[0] - 30, H.shape[0] - int(rx.max())))
        j0, j1 = (max(30, -int(ry.min())), min(H.shape[1] - 30, H.shape[1] - int(ry.max())))
        if i1 - i0 >= 8 and j1 - j0 >= 8:
            base = H[i0:i1, j0:j1]
            E = np.zeros(base.shape, np.float32)
            for a_, b_, c_ in zip(rx, ry, dz):
                E += np.minimum((H[i0 + a_:i1 + a_, j0 + b_:j1 + b_] - base - c_) ** 2, 1.0)
            idx = np.unravel_index(int(np.argmin(E)), E.shape)
            e = float(np.sqrt(E[idx] / len(dz)))
            E[max(idx[0] - 3, 0):idx[0] + 4, max(idx[1] - 3, 0):idx[1] + 4] = np.inf
            e2 = float(np.sqrt(float(E.min()) / len(dz)))
            if e < job['best'][0]:
                job['second'] = min(job['second'], job['best'][0], e2)
                job['best'] = (e, k, int(idx[0]) + i0, int(idx[1]) + j0)
            else:
                job['second'] = min(job['second'], e)
        job['k'] += 1
        if job['k'] < len(self.areas.names):
            return
        e, k, i, j = job['best']
        second = job['second']
        self.locate_job = None
        t_now = round(float(self.hist[-1][0]), 1) if self.hist else 0.0
        if k >= 0 and e <= LOCATE_RMS_M and (second >= LOCATE_RATIO * e) and (second - e >= LOCATE_GAP_M):
            H64, low = self.areas.grid(k)
            dock = np.array([float(i), float(j)]) + low
            self.area = (H64, low, dock, 0.0)
            self.area = (H64, low, dock, float(self.surveyed(np.zeros(2))) + DOCK_ZERO_M)
            self.located, self.loc_errs = (True, [])
            self.loc_grids = {}
            self.log.append(('LOCATED', t_now, self.areas.names[k], round(float(dock[0]), 1), round(float(dock[1]), 1), round(e, 3), round(second, 3), job['n']))
            self.relocate()
        elif TRACE:
            self.log.append(('locate-no', t_now, round(e, 3), round(second, 3), job['n']))

    def on_survey(self, eye, ray, lift=0.0):
        if self.area is None:
            return None
        eye, ray = (np.asarray(eye, float), np.asarray(ray, float))
        ts = np.arange(0.0, 150.0, 0.5)
        pts = eye[None, :] + ts[:, None] * ray[None, :]
        d = pts[:, 2] - (self.surveyed(pts[:, :2]) + lift)
        if d[0] <= 0:
            return None
        under = np.nonzero(d <= 0)[0]
        if not len(under):
            return None
        k = int(under[0])
        tt = ts[k - 1] + 0.5 * d[k - 1] / max(d[k - 1] - d[k], 1e-09)
        return eye + tt * ray

    def pull_in(self, eye, p):
        m = self.maps
        a_, b_ = (np.asarray(eye[:2], float), np.asarray(p[:2], float))
        d = b_ - a_
        length = float(np.hypot(*d))
        if length < 6.0:
            return None
        for back in np.arange(0.5, PULL_IN_M + 1e-06, 0.5):
            if back >= length - 5.0:
                break
            q = b_ - d / length * back
            c = m.cell(q)
            if m.inside[c] and m.edge_d[c] >= PULL_EDGE_M and (float(np.hypot(q[0], q[1])) >= DOCK_KEEP_M + 0.5):
                return q
        return None

    def on_ground(self, eye, ray, lift=0.0):
        if SURVEY_PLACE and self.area is not None:
            q = self.on_survey(eye, ray, lift)
            if q is not None:
                return q
        if self.hmap is not None:
            eye, ray = (np.asarray(eye, float), np.asarray(ray, float))
            t = np.arange(0.0, 150.0, 0.5)
            p = eye[None, :] + t[:, None] * ray[None, :]
            d = p[:, 2] - (self.ground_at(p[:, :2]) + lift)
            if d[0] <= 0:
                return None
            under = np.nonzero(d <= 0)[0]
            if not len(under):
                return None
            k = int(under[0])
            tt = t[k - 1] + 0.5 * d[k - 1] / max(d[k - 1] - d[k], 1e-09)
            return eye + tt * ray
        a, b, c = self.plane
        a = a + lift
        denom = ray[2] - b * ray[0] - c * ray[1]
        if denom > -0.001:
            return None
        t = (a + b * eye[0] + c * eye[1] - eye[2]) / denom
        return eye + t * ray if 0 < t < 150 else None

    def mark_seen(self, cam, image=None, thermal=False, zoom_focal=None, clear_ground=True):
        m = self.maps
        eye, f, up, right = cam
        focal, half_w, half_h = (THERMAL_F, 320.0, 256.0) if thermal else (zoom_focal or WIDE_F, 320.0, 240.0)
        g = self.ground_at(m.xy)
        pts = np.concatenate([m.xy, g[..., None]], -1) - eye
        depth = pts @ f
        ok = depth > 0.3
        sd = np.where(ok, depth, 1.0)
        u, v = (pts @ right / sd * focal, pts @ up / sd * focal)
        inf = ok & (np.abs(u) <= half_w) & (np.abs(v) <= half_h)
        dist = np.linalg.norm(pts, axis=-1)
        nrm = np.array([-self.plane[1], -self.plane[2], 1.0])
        nrm /= np.linalg.norm(nrm)
        facing = -(pts @ nrm) / np.maximum(dist, 1e-06)
        size = np.sqrt((sd / focal) ** 2 * (sd / np.maximum(dist, 1e-06)) / np.maximum(facing, 1e-06))
        seen = inf & (facing > 0)
        if zoom_focal is None:
            m.covered |= seen & (size <= COVER_PIX_M * 0.95)
        if not clear_ground:
            return
        top = pts + np.array([0.0, 0.0, BODY_TOP_M])
        dt = top @ f
        st = np.where(dt > 0.3, dt, 1.0)
        ut, vt = (top @ right / st * focal, top @ up / st * focal)
        whole = (dt > 0.3) & (np.abs(ut) <= half_w - 4.0) & (np.abs(u) <= half_w - 4.0) & (vt <= half_h - 4.0) & (v >= -half_h + 2.0)
        near = seen & whole & (size <= (THERMAL_CLEAR_PIX_M if thermal else SCAN_PIX_M if zoom_focal else CLEAR_PIX_M)) & ~m.cleared
        if not near.any():
            return
        clear = self.sight_from(eye, m.xy[near])
        if not thermal and image is not None:
            lum = np.asarray(image, np.float32)[:480, :640].reshape(60, 8, 80, 8, -1).mean((1, 3, 4))
            col = np.clip(((u[near] + 320.0) / 8.0).astype(int), 0, 79)
            row = np.clip(((240.0 - v[near]) / 8.0).astype(int), 0, 59)
            level = lum[row, col]
            if clear.sum() >= 20:
                self.bright = max(self.bright, float(np.percentile(level[clear], 90)))
            if self.bright > 0.08:
                dark = clear & (level < SHADE_REL * self.bright)
                cells = np.argwhere(near)
                m.shaded[cells[dark, 0], cells[dark, 1]] = True
                clear &= ~dark
            if self.bright > 1.15 * self.bar_at:
                self.bar_at = self.bright
                back = m.cleared & m.can_hold & (m.lum < SHADE_REL * self.bright)
                if back.any():
                    m.cleared[back], m.shaded[back], m.lum[back] = (False, True, np.inf)
                    m.changed()
            cells = np.argwhere(near)[clear]
            m.lum[cells[:, 0], cells[:, 1]] = level[clear]
        cells = np.argwhere(near)[clear]
        if len(cells):
            m.cleared[cells[:, 0], cells[:, 1]] = True
            m.shaded[cells[:, 0], cells[:, 1]] = False
            if thermal or zoom_focal is not None or image is None:
                m.lum[cells[:, 0], cells[:, 1]] = np.inf
            m.changed()

    def sight_from(self, eye, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        a = np.asarray(eye, float)[:2]
        ok = np.ones(len(pts), bool)
        ab = pts - a[None, :]
        L2 = np.maximum((ab * ab).sum(1), 1e-09)
        above = max(float(np.asarray(eye, float)[2]) - float(np.mean(self.ground_at(pts))) if len(pts) else CRUISE_M, 3.0)
        end = np.clip(1.0 - (UNDER_CROWN_M - SEEN_TOP_M) / max(above - SEEN_TOP_M, 1.0), 0.0, 1.0)
        for e, n, r in self.maps.crowns:
            c = np.array([e, n])
            t = np.clip(((c[None, :] - a[None, :]) * ab).sum(1) / L2, 0.0, end)
            ok &= np.hypot(*(a[None, :] + t[:, None] * ab - c[None, :]).T) >= 0.9 * r
        return ok

    def loc_correct(self, t, c, tr, tg, s1, s2, m1, m2, across, rise, near, steep, tall, h1, h2, body, spot):
        # u145L report head (fable_r2 C4): move the REPORTED point along the line of sight by the predicted correction
        m = {'cam': [np.asarray(v, float).round(4).tolist() for v in c['cam']], 'box': [round(float(v), 2) for v in c['box']], 'score': round(float(c.get('score', 0.0)), 3),
             'focal': None if c.get('focal') is None else float(c['focal']), 's1': np.asarray(s1, float).tolist(), 's2': np.asarray(s2, float).tolist(),
             'm1': int(m1), 'm2': int(m2), 'across': float(across), 'rise': float(rise), 'near': bool(near), 'steep': bool(steep), 'tall': bool(tall),
             'h1': None if h1 is None else float(h1), 'h2': None if h2 is None else float(h2), 'body': np.asarray(body, float).tolist(), 'spot': np.asarray(spot, float).tolist(),
             'under': bool(self.crown_in(tr['xy'], 1.0)), 'low': bool(tg.get('low')), 'far': bool(tg.get('far')), 'night': bool(self.night)}
        fp_ = self.foot_point(c)
        if fp_ is not None:
            g_ = self.surveyed(np.asarray(fp_[:2], float))
            m['foot'] = np.asarray(fp_, float).round(3).tolist()
            m['foot_ground'] = None if g_ is None else round(float(g_), 3)
        if self.maps is not None and len(self.maps.crowns):
            cr = np.asarray(self.maps.crowns, float)
            for nm, q_ in (('trxy', np.asarray(tr['xy'], float).round(3).tolist()), ('spot', m['spot']), ('foot', m.get('foot'))):
                if q_ is None:
                    continue
                dd = np.hypot(cr[:, 0] - float(q_[0]), cr[:, 1] - float(q_[1]))
                k_ = int(np.argmin(dd))
                m['crown_' + nm] = [round(float(cr[k_, 0]), 2), round(float(cr[k_, 1]), 2), round(float(cr[k_, 2]), 2), round(float(dd[k_]), 3)]
        if not self.lframes:
            return
        fts, img = min(self.lframes, key=lambda e: abs(e[0] - float(c['t'])))
        if abs(fts - float(c['t'])) > 0.02:  # u145L2 (audit c): the attempt's own frame or nothing
            self.loc_log.append({'t': round(float(t), 2), 'skip': 'no_frame'})
            return
        a = np.asarray(img, np.float32)
        x0, y0, x1, y1 = (float(v) for v in c['box'])
        cx, cy = ((x0 + x1) / 2, (y0 + y1) / 2)
        side = max(x1 - x0, y1 - y0, 8.0) * 1.3
        grid = (np.arange(96) + 0.5) * side / 96
        xs = np.clip((cx - side / 2 + grid).astype(int), 0, a.shape[1] - 1)
        ys = np.clip((cy - side / 2 + grid).astype(int), 0, a.shape[0] - 1)
        crop = a[ys][:, xs]
        if crop.ndim == 3:
            crop = crop[..., 0]
        crop = (np.clip(crop, 0.0, 1.0) * 255).astype(np.uint8).astype(np.float32) / 255.0
        if self.box_sess is not None and self.pending is not None:  # u145S: box head ALWAYS-REPLACE (analysis/box/train_box_full.py; replay = analysis/stack_read.py heads())
            try:
                bb_ = m['box']
                db_ = np.array([[(bb_[0] - (cx - side / 2)) / side, (bb_[1] - (cy - side / 2)) / side, (bb_[2] - (cx - side / 2)) / side, (bb_[3] - (cy - side / 2)) / side]], np.float32)
                w_, h_ = (bb_[2] - bb_[0], bb_[3] - bb_[1])
                rb_ = float(np.linalg.norm(np.asarray(m['body'], float) - np.asarray(m['cam'][0], float)))
                xs_ = np.array([[np.log(max(w_, 1.0)), np.log(max(h_, 1.0)), h_ / max(w_, 1.0), m['score'], m['focal'] / 1000.0, rb_, float(m['cam'][0][2]), float(m['under']), float(m['night']), float(bool(m.get('low'))), float(bool(m.get('far'))), float(bool(m.get('near'))), float(bool(m.get('steep'))), float(bool(m.get('tall')))]], np.float32)
                pb_, _pbad = self.box_sess.run(['box', 'pbad'], {'crop': crop[None].astype(np.float32), 'x': xs_, 'db': db_})
                nx0, ny0, nx1, ny1 = (float(v) * side for v in pb_[0])
                nx0, ny0, nx1, ny1 = (nx0 + cx - side / 2, ny0 + cy - side / 2, nx1 + cx - side / 2, ny1 + cy - side / 2)
                if all(map(math.isfinite, (nx0, ny0, nx1, ny1))) and nx1 > nx0 and ny1 > ny0 and np.all(np.isfinite(xs_)):
                    W_, H_ = (float(a.shape[1]), float(a.shape[0]))
                    sh_ = ((nx0 + nx1) / 2 / W_, (ny0 + ny1) / 2 / H_, (nx1 - nx0) / W_, (ny1 - ny0) / H_)
                    pd_ = self.pending
                    self.pending = (pd_[0], sh_) + tuple(pd_[2:])
                    self.loc_log.append({'t': round(float(t), 2), 'box_old': [round(float(v), 4) for v in pd_[1]], 'box_new': [round(float(v), 4) for v in sh_]})
                else:
                    self.loc_log.append({'t': round(float(t), 2), 'box_skip': 'not_finite'})
            except Exception as e_:
                self.loc_log.append({'t': round(float(t), 2), 'box_error': repr(e_)[:200]})
        x, u, sp = loc_features(m)
        if self.loc_sess is None:
            self.loc_log.append({'t': round(float(t), 2), 'skip': 'no_model'})
            return
        along, occ = self.loc_sess.run(['along', 'occ'], {'img': crop[None, None], 'x': x[None]})
        along, occ = (float(along[0]), float(occ[0]))
        new = sp + u * float(np.clip(along, -1.0, 6.0))
        if not (np.all(np.isfinite(x)) and np.isfinite(along) and np.isfinite(occ) and np.all(np.isfinite(new))):  # u145L2 (audit a)
            self.loc_log.append({'t': round(float(t), 2), 'skip': 'not_finite'})
            return
        row = {'t': round(float(t), 2), 'track': int(tr['id']), 'x': [round(float(v), 5) for v in x], 'along': round(along, 4), 'occ': round(occ, 4), 'spot': [round(float(v), 3) for v in sp], 'new': [round(float(v), 3) for v in new]}
        if LOC_HEAD == 1 or (LOC_HEAD == 3 and occ > 0.5):  # u145L2: 3 = move only when P(occluded) > 0.5 (ranking check variant)
            pd_ = self.pending
            self.pending = (pd_[0], pd_[1], float(new[0]), float(new[1])) + tuple(pd_[4:])
            row['applied'] = True
        self.loc_log.append(row)

    def boxes(self, kind, image):
        if self.truth is not None:
            rows = self.truth.get('feed' if kind == 'thermal' else kind, [])
            rows = [r for r in rows if r[4] >= ORACLE_MIN_PIXELS[kind]]
            self.seen_all[kind] = [(r[0], r[1], r[2], r[3], 0.99, 0 if r[5] == 'person' else 1 if r[8] else 2) for r in rows]
            return [(r[0], r[1], r[2], r[3], 0.99) for r in rows if r[5] == 'person']
        rows = (self.tdet if kind == 'thermal' else self.det)(image, DET_THR)
        if rows and len(rows[0]) == 5:
            rows = [r + (0,) for r in rows]
        if kind == 'thermal' and TREE_DET == 1 and self.tdet2 is not None and self.cam_now is not None and self.maps is not None and len(self.maps.crowns):
            rows = self.tree_rows(rows, image, self.cam_now)
        self.seen_all[kind] = rows
        self.det_seq, self.det_last_kind = (self.det_seq + 1, kind)
        return [r[:5] for r in rows if r[5] == 0]

    def second_due(self, tg, tr, warm):
        if not len(self.maps.crowns) or tg.get('blank', 0) + tg.get('lowbox', 0) < SECOND_AFTER or not self.crown_in(tr['xy'], SECOND_TRACK_PAD_M):
            return False
        return not any((b[4] >= SECOND_SKIP and abs((b[0] + b[2]) / 2 - 320.0) <= 160.0 and abs((b[1] + b[3]) / 2 - 256.0) <= 128.0 for b in warm))

    def second_opinion(self, cam, image, free, t_frame):
        self.counts['second_asked'] += 1
        out, used = (list(free), False)
        for r in self.tdet2(image, TREE_DET_SCORE):
            if int(r[5]) != 0:
                continue
            ray = self.pixel_ray(cam, *self.foot(*r[:4]), focal=THERMAL_F, cv=256.0)
            q = self.on_ground(cam[0], ray) if ray[2] < -0.001 else None
            if q is None or not self.crown_in(q[:2], TREE_DET_PAD_M):
                continue
            if self.pin_owner(cam, r[:5], focal=THERMAL_F, cv=256.0, t=t_frame) is not None:
                continue
            over = [box_iou(b[:4], r[:4]) for b in out]
            k = int(np.argmax(over)) if over else -1
            if k >= 0 and over[k] >= 0.5:
                if float(r[4]) > float(out[k][4]):
                    out[k] = tuple(out[k][:4]) + (float(r[4]),)
                    used = True
            elif k < 0 or over[k] < 0.1:
                out.append(tuple((float(v) for v in r[:5])))
                used = True
        if used:
            self.counts['second_used'] += 1
            self.log.append(('second', round(float(t_frame), 1), [(round(float(b[0])), round(float(b[1])), round(float(b[2])), round(float(b[3])), round(float(b[4]), 2)) for b in out][:4]))
        return out

    def tree_rows(self, rows, image, cam):
        ours = []
        for r in self.tdet2(image, TREE_DET_SCORE):
            if int(r[5]) != 0:
                continue
            ray = self.pixel_ray(cam, *self.foot(*r[:4]), focal=THERMAL_F, cv=256.0)
            q = self.on_ground(cam[0], ray) if ray[2] < -0.001 else None
            if q is not None and self.crown_in(q[:2], TREE_DET_PAD_M):
                ours.append(tuple(r[:6]))
        if not ours:
            return rows
        self.tree_n += len(ours)
        kept = [r for r in rows if not (int(r[5]) == 0 and any((box_iou(r[:4], o[:4]) >= 0.3 for o in ours)))]
        return sorted(kept + ours, key=lambda r: -float(r[4]))

    @staticmethod
    def foot(x0, y0, x1, y1):
        h, w = (y1 - y0, x1 - x0)
        if h > 1.25 * w:
            return ((x0 + x1) / 2, y1 - 0.06 * h)
        if w > 1.3 * h:
            return ((x0 + x1) / 2, (y0 + y1) / 2 + 0.1 * h)
        return ((x0 + x1) / 2, y1 - 0.25 * h)

    def track_of(self, p, make=True, new=False):
        near = min(self.tracks, key=lambda tr: np.hypot(*tr['xy'] - p), default=None)
        if not new and near is not None and (np.hypot(*near['xy'] - p) < SAME_M):
            return near
        if not make:
            return None
        tr = {'xy': np.asarray(p, float).copy(), 'pts': [], 'n': 0, 'reported': False, 'tried': 0, 'laser': None, 'empty': 0, 'dead': False, 'views': [], 'id': self.next_id, 'obs': [], 'warm': False, 'born': np.asarray(self.hist[-1][1][:2], float).copy() if self.hist else np.zeros(2), 'born_t': float(self.hist[-1][0]) if self.hist else 0.0}
        self.next_id += 1
        self.tracks.append(tr)
        return tr

    def ghost(self, tr):
        if tr['reported'] or tr.get('warm') or tr.get('zoomed') or (tr['n'] > GHOST_N):
            return False
        if tr['n'] <= JUNK_N and float(tr.get('best', 0.0)) < JUNK_SCORE:
            return True
        return any((o is not tr and o['reported'] and (np.hypot(*o['xy'] - tr['xy']) < GHOST_NEAR_M) and (not self.clash(o, self.shape(tr))) for o in self.tracks))

    @staticmethod
    def shape(tr):
        wide, tall = (tr.get('wide', 0), tr.get('tall', 0))
        return 'wide' if wide and (not tall) else 'tall' if tall and (not wide) else None

    @staticmethod
    def clash(tr, shp):
        if shp == 'wide':
            return tr.get('tall', 0) >= SHAPE_N and (not tr.get('wide', 0))
        if shp == 'tall':
            return tr.get('wide', 0) >= SHAPE_N and (not tr.get('tall', 0))
        return False

    def seen_away(self, o, now):
        last_home = max([float(o.get('home_t', -1000000000.0))] + [float(x_) for x_ in o.get('home_ts', [])])
        if o.get('aw_home') != last_home:
            o['aw_home'], o['aw_n'], o['aw_t0'], o['aw_t1'] = (last_home, 0, None, None)
            o['aw_last'] = max(float(o.get('aw_last', -1000000000.0)), last_home)
        pb = o.get('pin_body')
        if pb is None:
            return False
        pb = np.asarray(pb, float)
        new_ = []
        for fr_ in reversed(self.frames):
            if fr_[0] <= o['aw_last']:
                break
            if fr_[0] <= now + 0.2:
                new_.append(fr_)
        for tf_, cam_, boxes_, focal_, cv_ in reversed(new_):
            o['aw_last'] = tf_
            if float(np.linalg.norm(pb - cam_[0])) > SEEN_AWAY_M:
                continue
            uv_ = self.project(cam_, pb, focal=focal_, cv=cv_)
            if uv_ is None or not (20.0 <= uv_[0] <= 620.0 and 20.0 <= uv_[1] <= 2.0 * cv_ - 20.0):
                continue
            if any((self.box_holds(cam_, b_, pb, focal=focal_, cv=cv_) for b_ in boxes_)):
                o['aw_n'], o['aw_t0'], o['aw_t1'] = (0, None, None)
                continue
            o['aw_n'] += 1
            o['aw_t0'] = tf_ if o['aw_t0'] is None else o['aw_t0']
            o['aw_t1'] = tf_
        return o['aw_n'] >= SEEN_AWAY_N and o['aw_t1'] is not None and o['aw_t1'] - o['aw_t0'] >= SEEN_AWAY_S

    def near_home_q(self, o, spot, t):
        # the champion's near_home without its log line (this one is asked every decision)
        if not NEAR_HOME_RULE or o.get('pin') is None:
            return False
        pin, spot = (np.asarray(o['pin'], float), np.asarray(spot, float))
        if float(np.hypot(*spot - pin)) < NEAR_HOME_FAR_M:
            return False
        for tf, cam, boxes, focal, cv in reversed(self.frames):
            if tf < float(t) - NEAR_HOME_S:
                break
            if tf > float(t) + 0.2:
                continue
            for b in boxes:
                ray = self.pixel_ray(cam, *self.foot(*b[:4]), focal=focal, cv=cv)
                if ray[2] > -0.001:
                    continue
                g = self.on_ground(cam[0], ray)
                if g is None:
                    continue
                q = np.asarray(g[:2], float)
                if float(np.hypot(*q - pin)) <= NEAR_HOME_M and float(np.hypot(*q - spot)) >= NEAR_HOME_APART_M:
                    return True
        return False

    def walker_zone(self, xy, now):
        xy = np.asarray(xy, float)
        for o in self.tracks:
            if not o['reported'] or o.get('pin') is None or o.get('pin_body') is None or self.is_still(o):
                continue
            if self.crown_in(o['pin']) or float(np.hypot(*(np.asarray(o['pin'], float) - xy))) > min(WALK_ZONE_M, WALKER_ZONE_M):
                continue
            if self.home_fresh(o, xy, now) or self.near_home_q(o, xy, now):
                continue
            if WALKER_ZONE & 1 and o.get('walker'):
                return o
            if WALKER_ZONE & 2 and self.seen_away(o, now):
                return o
        return None

    def pin_seen(self, o, now):
        # What the frames since a reported person's report show of his pin (in view within SEEN_AWAY_M): when it was
        # last held by a box and when last empty, and the last frames that held it and showed other boxes besides
        # (where a second body can be seen at once). Kept on his track and brought up to date frame by frame.
        if o.get('ob_t0') is None:
            o['ob_t0'], o['ob_last'], o['ob_held'], o['ob_empty'] = (float(now), float(now), None, None)
            o['ob_frames'], o['ob_pair'] = ([], {})
        pb = o.get('pin_body')
        if pb is None:
            return
        pb = np.asarray(pb, float)
        fresh = []
        for fr_ in reversed(self.frames):
            if fr_[0] <= o['ob_last']:
                break
            if fr_[0] <= now + 0.2:
                fresh.append(fr_)
        for fr_ in reversed(fresh):
            tf_, cam_, boxes_, focal_, cv_ = fr_
            o['ob_last'] = tf_
            if float(np.linalg.norm(pb - cam_[0])) > SEEN_AWAY_M:
                continue
            uv_ = self.project(cam_, pb, focal=focal_, cv=cv_)
            if uv_ is None or not (20.0 <= uv_[0] <= 620.0 and 20.0 <= uv_[1] <= 2.0 * cv_ - 20.0):
                continue
            mine = next((k_ for k_, b_ in enumerate(boxes_) if self.box_holds(cam_, b_, pb, focal=focal_, cv=cv_)), None)
            if mine is None:
                o['ob_empty'] = tf_
                continue
            o['ob_held'] = tf_
            if len(boxes_) > 1:
                o['ob_frames'] = (o['ob_frames'] + [(fr_, mine)])[-40:]

    def two_bodies(self, o, tr, body):
        # Whether some frame since his report showed one box on the reported person's pin and another on this track.
        # A frame is put to a track once, and all the kept frames again when the track's place has moved.
        pair = o['ob_pair'].setdefault(tr['id'], [-1000000000.0, False, None])
        if pair[1]:
            return True
        if pair[2] is None or float(np.hypot(*body[:2] - pair[2])) > 0.3:
            pair[0], pair[2] = (-1000000000.0, np.asarray(body[:2], float).copy())
        for fr_, mine in o['ob_frames']:
            tf_, cam_, boxes_, focal_, cv_ = fr_
            if tf_ <= pair[0]:
                continue
            pair[0] = tf_
            if any((k_ != mine and self.box_holds(cam_, b_, body, focal=focal_, cv=cv_) for k_, b_ in enumerate(boxes_))):
                pair[1] = True
                break
        return pair[1]

    def one_body(self, tr, now):
        # See ONE_BODY: is this track the nearest reported person seen again, by what the frames have shown?
        xy = np.asarray(tr['xy'], float)
        best = None
        for o in self.tracks:
            if o is tr or not o['reported'] or o.get('pin') is None:
                continue
            self.pin_seen(o, now)
            d = float(np.hypot(*np.asarray(o['pin'], float)[:2] - xy))
            if d <= ONE_BODY_ZONE_M and now - o['ob_t0'] >= ONE_BODY_AFTER_S and (best is None or d < best[0]):
                best = (d, o)
        if best is None:
            return False
        d, o = best
        if frozenset((o['id'], tr['id'])) in self.apart:
            return False
        if o.get('pin_body') is not None and self.two_bodies(o, tr, np.array([xy[0], xy[1], float(self.ground_at(xy)) + 1.0])):
            return False
        held, empty = (o['ob_held'], o['ob_empty'])
        if empty is not None and (held is None or empty > held):
            return d <= ONE_BODY_M
        if held is not None:
            return ONE_BODY_HELD_M[0] <= d <= ONE_BODY_HELD_M[1]
        return False

    def deferred(self, tr):
        if self.ghost(tr):
            return True
        if tr.get('held'):
            if HELD_RETRY_S <= 0.0 or tr['held'] >= HELD_MAX:
                return True
            now_h = float(self.hist[-1][0]) if self.hist else 0.0
            if now_h - float(tr.get('held_t', -1e9)) < HELD_RETRY_S:
                return True
        if KNOWN_WALKER_RULE and (not tr['reported']) and (tr.get('companion_of') is None) and (tr.get('fix') is None) and any((o['reported'] and o.get('walker') and (o.get('pin') is not None) and (not self.is_still(o)) and (float(np.hypot(*np.asarray(o['pin'], float) - np.asarray(tr['xy'], float))) <= KNOWN_WALKER_M) for o in self.tracks)):
            return True
        if WALKER_ZONE & 3 and (not tr['reported']) and (tr.get('companion_of') is None) and (tr.get('fix') is None) and (not self.crown_in(tr['xy'])):
            now_w = float(self.hist[-1][0]) if self.hist else 0.0
            if self.walker_zone(tr['xy'], now_w) is not None:
                return True
        if ONE_BODY and (not tr['reported']) and (tr.get('companion_of') is None) and (tr.get('fix') is None) and (not self.crown_in(tr['xy'])):
            if self.one_body(tr, float(self.hist[-1][0]) if self.hist else 0.0):
                return True
        if BLANK_WAIT and (not tr['reported']) and tr.get('blank'):
            if self.low_owed(tr):
                return False
            return True
        return not tr['reported'] and (not tr.get('warm')) and (not tr.get('zoomed')) and (tr.get('empty', 0) >= 1) and (tr['n'] <= EMPTY_WAIT_N)

    def low_owed(self, tr):
        m = self.maps
        if not (LOW_LOOK and m is not None and len(m.crowns) and tr.get('warm') and (tr.get('low_tried', 0) == 0)):
            return False
        return bool(float(m.crown_gap[m.cell(tr['xy'])]) < LOW_AFTER_M)

    def proven(self, tr):
        if tr.get('warm') or tr['reported'] or tr.get('zoomed'):
            return True
        obs = tr.get('obs', [])
        for i in range(len(obs)):
            for j in range(i):
                if np.hypot(*obs[i][0] - obs[j][0]) >= SHADOW_MOVE_M and np.hypot(*obs[i][2] - obs[j][2]) <= STATIC_SAME_M:
                    return True
        return False

    def own_shadow(self, c, z, q, t):
        h = max(float(z) - float(self.ground_at(q)), 1.0)
        k = (q - c) / h
        if self.shadow is not None:
            off = h * self.shadow
            if float(np.hypot(*q - c - off)) <= max(1.2, 0.1 * float(np.hypot(*off))):
                self.shadow = 0.9 * self.shadow + 0.1 * k
                return True
        hit = False
        if self.shadow is None and self.hints:
            D = np.array(self.dets) if self.dets else np.zeros((0, 8))
            stays = bool(len(D) and ((np.hypot(D[:, 1] - c[0], D[:, 2] - c[1]) >= SHADOW_MOVE_M) & (np.hypot(D[:, 4] - q[0], D[:, 5] - q[1]) <= STATIC_SAME_M)).any())
            for hc, hk in self.hints:
                if not stays and np.hypot(*hc - c) >= SHADOW_MOVE_M and (float(np.hypot(*hk - k)) * h <= SHADOW_SAME_M):
                    self.shadow = 0.5 * (hk + k)
                    self.log.append(('SHADOW', round(float(t), 1), round(float(self.shadow[0]), 2), round(float(self.shadow[1]), 2), 'hint'))
                    self.purge_shadow()
                    return True
        if self.dets:
            D = np.array(self.dets)
            moved = np.hypot(D[:, 1] - c[0], D[:, 2] - c[1]) >= SHADOW_MOVE_M
            stays = bool((moved & (np.hypot(D[:, 4] - q[0], D[:, 5] - q[1]) <= STATIC_SAME_M)).any())
            same = moved & (np.hypot(D[:, 6] - k[0], D[:, 7] - k[1]) * h <= SHADOW_SAME_M)
            if not stays and self.shadow is None and same.any():
                places, ks = ([], [])
                for e in D[same]:
                    far = np.hypot(D[:, 1] - e[1], D[:, 2] - e[2]) >= SHADOW_MOVE_M
                    if (far & (np.hypot(D[:, 4] - e[4], D[:, 5] - e[5]) <= STATIC_SAME_M)).any():
                        continue
                    if all((np.hypot(e[1] - pl[0], e[2] - pl[1]) >= SHADOW_MOVE_M for pl in places)):
                        places.append(e[1:3])
                    ks.append(e[6:8])
                if len(places) >= SHADOW_NEED:
                    self.shadow = np.mean(np.array(ks + [k]), axis=0)
                    self.log.append(('SHADOW', round(float(t), 1), round(float(self.shadow[0]), 2), round(float(self.shadow[1]), 2)))
                    self.purge_shadow()
                    hit = True
        self.dets = (self.dets + [(float(t), float(c[0]), float(c[1]), h, float(q[0]), float(q[1]), float(k[0]), float(k[1]))])[-400:]
        return hit

    def purge_shadow(self):
        gone = []
        for tr in self.tracks:
            obs = tr.get('obs', [])
            if tr['reported'] or tr.get('warm') or (not obs) or tr.get('zoomed'):
                continue
            if all((np.hypot(*o[2] - o[0] - o[1] * self.shadow) <= max(1.5, 0.12 * o[1] * float(np.hypot(*self.shadow))) for o in obs)):
                gone.append(tr)
        for tr in gone:
            tr['dead'] = True
        keep = self.target.get('track') if self.target is not None else None
        self.tracks = [tr for tr in self.tracks if not any((tr is g for g in gone)) or tr is keep]
        if gone:
            self.sync_people()

    def look_wide(self, image, cam, t=0.0):
        m = self.maps
        c = np.asarray(cam[0][:2], float).copy()
        taken = {}
        seen_now = self.boxes('feed', image)
        at_pins = {}
        for k_, (x0, y0, x1, y1, s) in enumerate(seen_now):
            o_ = self.pin_owner(cam, (x0, y0, x1, y1, s), t=t, among=seen_now, flat=True) if s >= HOME_BOX_SCORE else None
            if o_ is not None:
                at_pins[k_] = o_
                taken.setdefault(o_['id'], (x0, y0, x1, y1))
        for k_, (x0, y0, x1, y1, s) in enumerate(seen_now):
            if k_ in at_pins:
                self.drop_note('feed', (x0, y0, x1, y1), s, 'pin')
                continue
            if UNDER_MODEL:
                self.crown_evidence(cam, (x0, y0, x1, y1), WIDE_F, 240.0, float(s))
            mid = self.on_ground(cam[0], self.pixel_ray(cam, (x0 + x1) / 2, (y0 + y1) / 2))
            if mid is not None and self.truth is None and self.own_shadow(c, float(cam[0][2]), np.asarray(mid[:2], float), t):
                self.drop_note('feed', (x0, y0, x1, y1), s, 'shadow')
                continue
            size = max(x1 - x0, y1 - y0)
            weak = WIDE_WEAK_SCORE <= s < WIDE_MIN_SCORE and size >= WIDE_MIN_PX
            if s < WIDE_MIN_SCORE and (not weak) or size < WIDE_SMALL_PX:
                self.drop_note('feed', (x0, y0, x1, y1), s, 'small' if size < WIDE_SMALL_PX else 'score')
                if size >= WIDE_SMALL_PX:
                    self.faint(cam, (x0, y0, x1, y1), float(s), float(t), float(size))
                continue
            ray = self.pixel_ray(cam, *self.foot(x0, y0, x1, y1))
            p = self.on_ground(cam[0], ray)
            if p is None:
                self.drop_note('feed', (x0, y0, x1, y1), s, 'no-ground')
                continue
            if np.hypot(p[0], p[1]) < DOCK_KEEP_M:
                self.drop_note('feed', (x0, y0, x1, y1), s, 'dock')
                continue
            spot = m.stand_spot(p[:2])
            if spot is None and SURVEY_PLACE and (s >= WIDE_MIN_SCORE) and (size >= WIDE_MIN_PX):
                spot = self.pull_in(cam[0], p)
            if spot is None:
                self.drop_note('feed', (x0, y0, x1, y1), s, 'no-spot')
                continue
            seen = [(cam[0].copy(), ray, size ** 2, None if mid is None else (c, max(float(cam[0][2]) - float(self.ground_at(mid[:2])), 1.0), np.asarray(mid[:2], float)))]
            shp = shape_of(x1 - x0, y1 - y0)
            near0 = self.track_of(spot, make=False)
            other_body = near0 is not None and self.clash(near0, shp)
            if size < WIDE_MIN_PX and (near0 is None or (other_body and s < SHAPE_SURE)):
                self.small = [e for e in self.small if t - e[0] <= SMALL_KEEP_S][-80:] + [(t, np.asarray(spot, float).copy(), seen[0], 2 if s >= SMALL_SURE else 1)]
                same = [e for e in self.small if np.hypot(*e[1] - spot) <= SMALL_SAME_M]
                if sum((e[3] for e in same)) < SMALL_NEED:
                    self.drop_note('feed', (x0, y0, x1, y1), s, 'small-wait')
                    continue
                spot = np.mean(np.array([e[1] for e in same]), axis=0)
                seen = [e[2] for e in same]
                self.small = [e for e in self.small if not any((e is x for x in same))]
            near = self.track_of(spot, make=False)
            box = (x0, y0, x1, y1)
            if near is not None and (near['id'] in taken and box_iou(box, taken[near['id']]) < APART_IOU or self.clash(near, shp)):
                own = min((o for o in self.tracks if o['id'] not in taken and o is not near and (not self.clash(o, shp)) and (np.hypot(*o['xy'] - spot) < SAME_M + APART_M)), key=lambda o: np.hypot(*o['xy'] - spot), default=None)
                tr = own if own is not None else self.track_of(spot, new=True)
                self.apart.add(frozenset((near['id'], tr['id'])))
                fresh = own is None
            else:
                fresh = near is None
                tr = near if near is not None else self.track_of(spot)
            taken.setdefault(tr['id'], box)
            if fresh and weak:
                tr['weak'] = True
            elif not weak:
                tr['weak'] = False
            tr['best'] = max(tr.get('best', 0.0), float(s))
            if shp is not None:
                tr[shp] = tr.get(shp, 0) + 1
            if FROM_LOOK and (not tr['reported']) and (not weak) and (size >= WIDE_MIN_PX):
                self.note_from(tr, cam, (x0, y0, x1, y1), s, t, colour=True)
            for eye, r_, w, ob in seen:
                tr['rays'] = (tr.get('rays', []) + [(eye, r_, w)])[-10:]
                tr['n'] += 1
                if ob is not None:
                    obs = tr['obs'] + [ob]
                    tr['obs'] = obs if len(obs) <= 14 else obs[:4] + obs[-10:]
            self.place(tr)
        self.merge()
        self.sync_people()
        self.wide_seen = (float(t), cam, [r for r in self.seen_all.get('feed', []) if r[5] == 0])
        self.frames = (self.frames + [(float(t), cam, [r[:4] for r in self.wide_seen[2] if r[4] >= HOME_BOX_SCORE], WIDE_F, 240.0)])[-300:]

    def faint(self, cam, box, s, t, size):
        ray = self.pixel_ray(cam, *self.foot(*box))
        p = self.on_ground(cam[0], ray)
        if p is None or np.hypot(p[0], p[1]) < DOCK_KEEP_M:
            return
        spot = self.maps.stand_spot(p[:2])
        if spot is None or self.track_of(spot, make=False) is not None:
            return
        spot = np.asarray(spot, float).copy()
        self.faints = [e for e in self.faints if t - e[0] <= FAINT_KEEP_S][-120:] + [(t, spot, (cam[0].copy(), ray, size ** 2), s)]
        same = [e for e in self.faints if np.hypot(*e[1] - spot) <= FAINT_SAME_M]
        if len(same) < (FAINT_NEED if FAINT_NEED > 0 else FAINT_WOULD):
            return
        self.faints = [e for e in self.faints if not any((e is x for x in same))]
        self.counts['faint_would'] += 1
        if FAINT_NEED <= 0:
            return
        tr = self.track_of(np.mean(np.array([e[1] for e in same]), axis=0), new=True)
        tr['weak'], tr['best'], tr['faint'] = (True, max((e[3] for e in same)), True)
        for _t, _spot, seen, _s in same:
            tr['rays'] = (tr.get('rays', []) + [seen])[-10:]
            tr['n'] += 1
        self.place(tr)
        self.log.append(('faint', round(t, 1), round(float(tr['xy'][0]), 1), round(float(tr['xy'][1]), 1), tr['n'], round(float(tr['best']), 2)))

    def place(self, tr):
        if tr.get('pin') is not None:
            tr['xy'] = np.asarray(tr['pin'], float)
            return
        if tr.get('fix') is not None:
            tr['xy'] = np.asarray(tr['fix'], float)
            return
        pts, ws = ([], [])
        for eye, ray, w in tr.get('rays', []):
            q = self.on_ground(eye, ray)
            if q is not None:
                pts.append(q[:2])
                ws.append(w)
        if pts:
            P, W = (np.array(pts), np.array(ws))
            tr['xy'] = (P * W[:, None]).sum(0) / W.sum()

    def relocate(self):
        if self.tracks:
            for tr in self.tracks:
                self.place(tr)
            self.merge()
            self.sync_people()

    def merge(self):
        for tr in self.tracks:
            if not tr['reported'] and (not self.maps.plausible(tr['xy'])):
                spot = self.maps.stand_spot(tr['xy'])
                if spot is not None and np.hypot(tr['xy'][0], tr['xy'][1]) >= DOCK_KEEP_M:
                    tr['xy'] = spot
        self.tracks = [tr for tr in self.tracks if tr['reported'] or self.maps.plausible(tr['xy']) or (self.target is not None and self.target.get('track') is tr)]
        k = 0
        while k < len(self.tracks):
            a = self.tracks[k]
            other = next((b for b in self.tracks[k + 1:] if np.hypot(*a['xy'] - b['xy']) < (SAME_REPORTED_M if a['reported'] or b['reported'] else SAME_M) and (not (a['reported'] and b['reported'])) and (not (a['reported'] and a.get('pin_body') is not None or (b['reported'] and b.get('pin_body') is not None))) and (frozenset((a['id'], b['id'])) not in self.apart or ((a['reported'] or b['reported']) and np.hypot(*a['xy'] - b['xy']) < OWN_M))), None)
            if other is None:
                k += 1
                continue
            if a['reported'] and other['reported']:
                k += 1
                continue
            keep, drop = (a, other) if (a['reported'] or a['n'] >= other['n']) and (not other['reported']) else (other, a)
            keep['rays'] = (keep.get('rays', []) + drop.get('rays', []))[-12:]
            keep['n'] += drop['n']
            keep['reported'] = keep['reported'] or drop['reported']
            keep['empty'], keep['views'] = (max(keep.get('empty', 0), drop.get('empty', 0)), keep.get('views', []) + drop.get('views', []))
            keep['views_saw'] = keep.get('views_saw', []) + drop.get('views_saw', [])
            keep['dead'] = keep.get('dead', False) and drop.get('dead', False)
            keep['blank'] = bool(keep.get('blank')) and bool(drop.get('blank'))
            keep['tlooks_past'] = (keep.get('tlooks_past', []) + drop.get('tlooks_past', []))[-12:]
            keep['zooms_past'] = keep.get('zooms_past', 0) + drop.get('zooms_past', 0)
            obs = keep.get('obs', []) + drop.get('obs', [])
            keep['obs'] = obs if len(obs) <= 14 else obs[:4] + obs[-10:]
            keep['warm'] = keep.get('warm', False) or drop.get('warm', False)
            keep['best'] = max(keep.get('best', 0.0), drop.get('best', 0.0))
            keep['weak'] = bool(keep.get('weak')) and bool(drop.get('weak'))
            keep['glance_empty'] = min(keep.get('glance_empty', 0), drop.get('glance_empty', 0))
            keep['zoomed'] = keep.get('zoomed', False) or drop.get('zoomed', False)
            if self.target is not None and self.target.get('track') is drop:
                self.target['track'] = keep
            if self.zoom_wait is not None and self.zoom_wait['track'] is drop:
                self.zoom_wait['track'] = keep
            keep['tried'] = max(keep['tried'], drop['tried'])
            if keep.get('fix') is None and drop.get('fix') is not None:
                keep['fix'], keep['fix_g'] = (drop['fix'], drop.get('fix_g'))
            keep['held'] = max(keep.get('held', 0), drop.get('held', 0))
            if drop.get('from') is not None and (keep.get('from') is None or drop['from']['score'] > keep['from']['score']):
                keep['from'] = drop['from']
            keep['from_tried'] = max(keep.get('from_tried', 0), drop.get('from_tried', 0))
            self.tracks = [x for x in self.tracks if x is not drop]
            self.place(keep)

    def sync_people(self):
        people = [tr['xy'].tolist() for tr in self.tracks]
        cells = sorted((self.maps.cell(p) for p in people))
        if KEEP_OFF_FIX:
            grounds = [None if tr.get('fix_g') is None else round(float(tr['fix_g']), 1) for tr in self.tracks]
            if cells == getattr(self.maps, 'people_cells', None) and grounds == self.maps.people_g:
                self.maps.people = people
                return
            self.maps.people, self.maps.people_cells, self.maps.people_g = (people, cells, grounds)
            self.maps.home_dp = None
            self.maps.changed()
            return
        if cells == getattr(self.maps, 'people_cells', None):
            self.maps.people = people
            return
        self.maps.people, self.maps.people_cells = (people, cells)
        self.maps.home_dp = None
        self.maps.changed()

    def act(self, observation):
        state = np.asarray(observation['state'], np.float64)
        key = state.tobytes()
        gv = self.gv
        if key == self._asked:
            # Asked twice: the answer just given was struck for its time, and its time is not charged to the window.
            gv['strikes'] += 1
            if gv['n'] > 1:
                spent = gv['used']
                gv['used'] = max(0.0, spent - gv['last'])
                gv['lim'] = spent if gv['lim'] is None else min(gv['lim'], spent)
            return self._answer.copy()
        gv['began'], gv['read'] = (time.perf_counter(), None)
        gv['n'] += 1
        if (gv['n'] - 1) // 5 != gv['win']:
            gv['win'], gv['used'] = ((gv['n'] - 1) // 5, 0.0)
        try:
            a = self._act(observation, state)
        except Exception as exc:
            # A fault in one decision must not end the patrol: a seed the model abandons scores 0 and counts every
            # person on the field as missed, the ones already reported included. The aircraft holds still for this
            # decision (all sticks at rest, no button pressed) and the next decision starts from the state as it is.
            self.faults = getattr(self, 'faults', 0) + 1
            if self.faults <= 20:
                self.log.append(('FAULT', self.faults, type(exc).__name__, str(exc)[:160]))
            a = np.zeros(ACTION_DIM, np.float32)
            self.held = a
            self.p1_hold = False  # u134T: a faulted decision presses nothing and leaves no held flag
        gv['last'] = time.perf_counter() - gv['began']
        if gv['n'] > 1:
            gv['used'] += gv['last']
        if gv['read'] is not None:
            gv['cost'][gv['read']] = (gv['cost'].get(gv['read'], []) + [gv['last']])[-6:]
        self._asked, self._answer = (key, a.copy())
        return a

    def guard_lets(self, key):
        # Whether this camera frame is read (TF2_GUARD): 'z' a zoom, otherwise the feed and the pilot's mode.
        gv = self.gv
        n = gv['strikes']
        if n < GUARD_BLIND and key == 'z':
            gv['zread'] = gv['win']
        if n < GUARD_FROM:
            gv['read'] = key
            return True
        if n >= GUARD_BLIND:
            gv['unread'] += 1
            return False
        over = False
        if key != 'z':
            over = n >= GUARD_HALF
            if not over and gv['lim'] is not None and gv['cost'].get(key):
                over = gv['used'] + (time.perf_counter() - gv['began']) + max(gv['cost'][key]) > GUARD_KEEP * gv['lim']
        if over and (not gv['passed']):
            gv['passed'] = True
            gv['unread'] += 1
            return False
        gv['passed'] = False
        gv['read'] = key
        return True

    def guard_zoom(self):
        # Whether a zoom may be asked for now (TF2_GUARD): once strikes have come, one a window, and at the end none.
        gv = self.gv
        if gv['strikes'] < GUARD_FROM:
            return True
        return gv['strikes'] < GUARD_BLIND and gv['zread'] != gv['win'] and (gv['zask'] != gv['win'])

    def _act(self, observation, state):
        self.truth = observation.get('_truth')
        if LOC_HEAD and 'thermal' in observation:
            ft_ = HORIZON_S - float(state[TIME_LEFT]) - float(state[FRAME_AGE])
            if not self.lframes or abs(self.lframes[-1][0] - ft_) > 0.02:
                self.lframes.append((ft_, observation['thermal']))
                del self.lframes[:-12]
        t = HORIZON_S - float(state[TIME_LEFT])
        self.zooms_left = int(round(float(state[ZOOMS_LEFT])))
        pos = state[POS].copy()
        self.hist = (self.hist + [(t, pos, float(state[HEAD]), float(state[TILT]))])[-40:]
        if self.maps is None:
            self.read_map(observation.get('site_map'))
        if state[GROUND_OK] > 0.5 and 0.5 < state[GROUND_D] < 16.0 and (np.hypot(*pos[:2]) > 2.5):
            self.ground.append((pos[0], pos[1], pos[2] - state[GROUND_D]))
            if LOCATE:
                self.locate_note(float(pos[0]), float(pos[1]), float(pos[2] - state[GROUND_D]))
            if len(self.ground) % 10 == 0:
                self.fit_ground()
        lp = state[LASER_POINT].copy()
        if int(round(state[LASER_STATUS])) == 0 and state[LASER_RANGE] > 0 and (self.last_lp is None or np.linalg.norm(lp - self.last_lp) > 1e-06) and self.laser_on_ground(lp):
            for _ in range(5):
                self.ground.append((lp[0], lp[1], lp[2]))
            if LOCATE:
                self.locate_note(float(lp[0]), float(lp[1]), float(lp[2]))
            self.fit_ground()
            self.relocate()
        self.last_lp = lp
        if LOCATE and self.maps is not None:
            self.locate_step()
        a = np.zeros(ACTION_DIM, np.float32)
        if self.night is None:
            if float(state[FRAME_AGE]) < 0.11:
                self.light.append(float(np.asarray(observation['rgb'], np.float32).mean()))
            if len(self.light) >= 3:
                self.night = max(self.light) < NIGHT_LIGHT
                if self.night and getattr(self, 'det_night', None) is not None:
                    self.det = self.det_night
                if self.night and getattr(self, 'tdet_night', None) is not None:
                    self.tdet = self.tdet_night
                self.log.append(('LIGHT', [round(v, 4) for v in self.light], 'night' if self.night else 'day'))
        else:
            a[I_NIGHT] = 1.0
        self.tilt(a, SPIN_TILT_DEG)
        phase = int(round(state[PHASE]))
        age, zage = (float(state[FRAME_AGE]), float(state[ZOOM_AGE]))
        fresh = self.last_age is not None and age < self.last_age - 1e-06
        zlens = int(round(state[ZOOM_LENS]))
        zfresh = self.last_zoom_age is not None and zlens > 0 and (zage < self.last_zoom_age - 1e-06 or self.last_zoom_lens == 0)
        self.last_age, self.last_zoom_age, self.last_zoom_lens = (age, zage, zlens)
        if self.zoom_wait is not None and t - self.zoom_wait['t'] > 2.0:
            self.zoom_wait = None
        if phase == DOCKED:
            self.press(a, I_TAKE_OFF)
        elif phase == FLYING and self.maps is not None:
            zoom_now = zfresh and self.zoom_wait is not None
            if fresh and self.pending is not None and (self.pending[0] == 'feed'):
                self.pending = None
            if fresh and len(self.hist) > 2:
                self.wide_due = (self.camera_at(t - age), int(round(state[CAMERA_FEED])), t - age)
            if zoom_now and GUARD and (not self.guard_lets('z')):
                pass
            elif zoom_now:
                self.look_zoom(np.asarray(observation['zoom'], np.float32), state)
            elif self.wide_due is not None and GUARD and (not self.guard_lets(('t' if self.wide_due[1] == 1 else 'c') + (self.mode if self.mode in ('confirm', 'under') else ''))):
                self.wide_due = None
            elif self.wide_due is not None:
                (cam, feed, t_frame), self.wide_due = (self.wide_due, None)
                self.cam_now = cam
                self.feed_t = t_frame
                seq0 = self.det_seq
                if feed == 1:
                    image = np.asarray(observation['thermal'], np.float32)
                    if self.mode == 'confirm':
                        self.look_thermal(image, cam, t_frame)
                    elif self.mode == 'under':
                        self.look_under(image, cam, t_frame)
                    else:
                        self.mark_seen(cam, thermal=True)
                        self.look_thermal_wide(image, cam)
                        if self.mode == 'beast':
                            self.look_beast(cam, t_frame)
                else:
                    image = np.asarray(observation['rgb'], np.float32)
                    if image.max() > 0 or self.truth is not None:
                        if UNDER_COLOUR and self.mode == 'under' and (not self.night):
                            self.look_under(image, cam, t_frame, kind='feed')
                        else:
                            self.mark_seen(cam, image, clear_ground=not self.night)
                            self.look_wide(image, cam, t_frame)
                if SIDE_ALL and feed == 1 and ((SIDE_ALL & 1 and self.mode == 'confirm') or (SIDE_ALL & 2 and self.mode == 'under')):
                    if SIDE_ALL & 4 and self.mode == 'confirm' and self.det_seq == seq0:
                        self.boxes('thermal', image)
                    if self.det_seq != seq0 and self.det_last_kind == 'thermal':
                        self.side_all(cam, t_frame)
                if BEAST_RULE and self.det_seq != seq0 and (self.det_last_kind in ('feed', 'thermal')):
                    self.note_beasts(self.det_last_kind, cam, t_frame)
            self.decide(state, a, t)
            if BEAST_FREE and self.free_beast is not None:
                self.free_press(a)
            self.govern(state, a)
            self.report(a)
        if a[I_ZOOM] > 0.5:
            self.gv['zask'] = self.gv['win']
        self.held = a
        if self.p1_hold:  # u145T: the next step sees the button as held, exactly as after a real press
            self.held = a.copy()
            self.held[I_REPORT] = 1.0
            self.p1_hold = False
        return a

    def laser_on_ground(self, lp):
        m = self.maps
        if m is None or np.hypot(lp[0], lp[1]) < 2.5:
            return False
        if not (m.low[0] <= lp[0] <= m.low[0] + GRID_M * (m.shape[0] - 1) and m.low[1] <= lp[1] <= m.low[1] + GRID_M * (m.shape[1] - 1)):
            return False
        c = m.cell(lp[:2])
        if not m.inside[c] or m.crown_gap[c] <= 0.5:
            return False
        return all((np.hypot(*tr['xy'] - lp[:2]) > 1.5 for tr in self.tracks))

    def read_map(self, site_map):
        if site_map is None:
            return
        s = np.asarray(site_map, np.float64)
        k = int(round(s[SITE_FENCE_COUNT]))
        if k < 3:
            return
        edge = s[SITE_FENCE:SITE_FENCE + 2 * k].reshape(k, 2)
        rows = s[SITE_CROWNS:SITE_CROWNS + 5 * int(round(s[SITE_CROWN_COUNT]))].reshape(-1, 5)
        crowns = np.column_stack([rows[:, 0], rows[:, 1], rows[:, 2] / 2.0])
        self.maps = Maps(edge, crowns)
        self.scan_done = np.zeros(self.maps.shape, bool)
        self.hmap = None
        known = self.known_field(edge)
        self.find_area(rows)
        self.cover_field = int(sum((bool(self.maps.inside[self.maps.cell(c[:2])]) for c in crowns))) >= COVER_LEAST_CROWNS
        if LOCATE and self.area is None and (self.areas is None):
            try:
                self.areas = Areas(Path(__file__).resolve().parent / AREAS_FILE)
            except Exception:
                self.loc_off = True
        self.hmap = known
        if known is not None:
            g = self.ground_at(self.maps.xy)
            ins = self.maps.inside
            A = np.column_stack([np.ones(int(ins.sum())), self.maps.xy[ins][:, 0], self.maps.xy[ins][:, 1]])
            self.plane = np.linalg.lstsq(A, g[ins], rcond=None)[0]
            self.plane_ok, self._ground_set = (True, True)
            self.maps.ground = np.asarray(g, float)
            self.maps.home_dp = None
            self.maps.changed()

    def press(self, a, i):
        a[i] = 0.0 if self.held[i] > 0.5 else 1.0

    @staticmethod
    def tilt(a, deg):
        a[I_GIMBAL] = np.clip((deg - GIMBAL_RANGE[0]) / (GIMBAL_RANGE[1] - GIMBAL_RANGE[0]) * 2 - 1, -1, 1)

    def home_needed(self, xy):
        if GIVE_UP_LANDING and getattr(self, 'no_landing', False):
            return END_SPARE_S
        m = self.maps
        if m is None:
            return HOME_BASE_S + HOME_S_PER_M * 1.4 * float(np.hypot(*xy))
        if m.home_dp is None:
            m.home_dp = m.spread(self.home_mask(), m.cell(np.zeros(2)))
        c = m.cell(xy)
        way = float(m.home_dp[c])
        if not math.isfinite(way):
            way = float(m.home_d[c])
        if not math.isfinite(way):
            way = 1.4 * float(np.hypot(*xy))
        return HOME_BASE_S + HOME_S_PER_M * way

    def decide(self, state, a, t):
        xy = state[POS][:2]
        what = self.mode if self.mode != 'confirm' or self.target is None else 'confirm_fly' if self.target['arrived'] is None else 'confirm_look'
        self.spent[what] = self.spent.get(what, 0.0) + (t - self.last_t if self.last_t is not None else 0.0)
        self.last_t = t
        time_left = self.time_left = float(state[TIME_LEFT])
        if STILL_RULE:
            self.keep_still(np.asarray(xy, float), t)
        if self.mode != 'home' and time_left < self.home_needed(xy):
            if STAY_OUT and self.stay_out(xy, time_left):
                pass
            elif GIVE_UP_LANDING and (not getattr(self, 'no_landing', False)) and (time_left > END_SPARE_S + 6.0) and self.work_left(xy):
                self.no_landing = True
                self.log.append(('NOLAND', round(t, 1), self.mode))
            else:
                self.mode, self.leg = ('home', None)
                self.under = None
        if self.mode == 'home' and self.plane_ok and (self.held[I_RETURN] <= 0.5):
            if not (STAY_OUT and self.late_pick(xy, time_left)):
                if not self.late_visit(xy, time_left) and BEAST_RULE:
                    job = self.beast_pick(xy, time_left)
                    if job is not None:
                        self.beast_start(job[0], job[1], 'instead of the way home')
                        self.mode, self.goal, self.leg = ('beast', job[1], None)
        if self.mode == 'home' and (not self.log or self.log[-1][0] not in ('HOME', 'HOME2', 'TIME', 'UNDER')):
            first = not any((x[0] == 'HOME' for x in self.log))
            way = float(self.maps.home_d[self.maps.cell(xy)])
            self.log.append(('HOME' if first else 'HOME2', round(t, 1), len(self.tracks), sum((tr['reported'] for tr in self.tracks)), int((~self.maps.cleared).sum()), round(float(np.hypot(*xy)), 1), round(way, 1) if math.isfinite(way) else -1.0))
            self.log.append(('TIME', {k: round(v, 1) for k, v in self.spent.items()}))
            if UNDER_SEARCH and self.maps is not None and len(self.maps.crowns):
                left = int(self.under_cells().sum())
                self.log.append(('UNDER', int(self.under_core.sum()), left, len(self.under_from)))
        if self.mode == 'climb':
            self.hover(state, a)
            if float(state[7]) >= CRUISE_M - 1.0:
                self.mode = 'next'
            else:
                return
        if self.mode == 'takeoff':
            self.mode = 'spin'
            self.spin_left = SPIN_FRAMES + 1
            self.spin_at = xy.copy()
        if self.mode == 'spin' and self.night:
            self.mode, self.tspin, self.tspin_tilt = ('tspin', t, self.night_tilt(state))
        if self.mode == 'spin':
            a[I_TURN] = 1.0
            hag = float(state[2] - self.ground_at(xy)) if self.plane_ok else CRUISE_M
            self.tilt(a, self.colour_tilt(hag))
            if self.last_age is not None and state[FRAME_AGE] < 0.11:
                pass
            self.spin_left -= 1.0 / 5.0
            if self.spin_left <= 0:
                self.mode = 'next'
                shade, tilt = self.shade_in_reach(state)
                if shade >= TSPIN_NEED and time_left > self.home_needed(xy) + TSPIN_S + 6.0:
                    self.mode, self.tspin, self.tspin_tilt = ('tspin', t, tilt)
                else:
                    self.keep_promise()
            self.hold(state, a, self.spin_at)
            return
        if self.mode == 'tspin':
            a[I_THERMAL] = 1.0
            a[I_TURN] = TSPIN_DPS / YAW_MAX_DPS
            self.tilt(a, self.tspin_tilt)
            if t - self.tspin >= TSPIN_S:
                self.mode = 'next'
                self.keep_promise()
            self.hold(state, a, self.spin_at)
            return
        if self.mode == 'next':
            seen = (self.maps.version, self.plane_ok, len(self.tracks))
            if self._idle is not None and self._idle[0] == seen and (t < self._idle[1]):
                self.hover(state, a)
                return
            self.promise, self.promise_live = (None, False)
            self.mode, self.goal, self.leg = self.choose(xy, time_left)
            if self.mode == 'respin':
                self.mode, self.spin_left, self.spin_at = ('spin', SPIN_FRAMES + 1, xy.copy())
            if self.mode == 'glance':
                tr_g = self.glance_pick(xy, self.tracks)
                if tr_g is None:
                    self.mode = 'next'
                else:
                    self.start_glance(tr_g, xy, t, ('next', None, None))
            self.leg_ids = {tr['id'] for tr in self.waiting(xy)} if self.plane_ok else set()
            self.scan_since = t if self.mode == 'scan' else None
            self._idle = (seen, t + 1.0) if self.mode == 'next' else None
        if self.mode in ('go', 'fill_go', 'go_scan', 'scan') and self.plane_ok and (self.zoom_wait is None) and (self.pending is None):
            fresh = [tr for tr in self.tracks if tr['id'] not in self.leg_ids and (not tr['reported']) and (not tr.get('dead'))]
            short = self.time_left <= self.home_needed(xy) + VISIT_ALL_S
            new = [tr for tr in self.waiting(xy) if tr['id'] not in self.leg_ids and (tr.get('warm') or tr.get('zoomed') or short)]
            tr_g = self.glance_pick(xy, fresh) if fresh and self.mode == 'scan' and (float(np.hypot(*state[4:6])) < 0.5) else None
            if tr_g is not None:
                self.scan = None
                self.leg_ids.add(tr_g['id'])
                self.start_glance(tr_g, xy, t, ('scan', None, None))
                self.mode = 'glance'
            elif new:
                self.leg_ids |= {tr['id'] for tr in new}
                vp = self.visit_now(xy, new, 'viewpoint, on the way to a stop')
                if vp is not None:
                    self.promise, self.promise_live, self.scan = (None, False, None)
                    self.mode, self.goal, self.leg = ('confirm', vp, None)
        if self.mode in ('go', 'fill_go'):
            if self.fly_to(state, a, self.goal):
                self.mode = 'spin'
                self.spin_left = SPIN_FRAMES + 1
                self.spin_at = xy.copy()
                self.stops.append(xy.copy())
                self.scan_done[:] = False
                self.promise_live = self.promise is not None
            return
        if self.mode == 'confirm':
            self.do_confirm(state, a, t)
            return
        if self.mode == 'beast':
            self.do_beast(state, a, t)
            return
        if self.mode == 'go_under':
            if self.fly_to(state, a, self.goal):
                self.mode = 'under'
                self.under = {'at': np.asarray(self.goal, float).copy(), 'phase': 'down', 'since': t, 'swept': 0.0, 'start': None, 'span': None, 'hit': None, 'tried': []}
                self.log.append(('under', round(float(self.goal[0]), 1), round(float(self.goal[1]), 1), round(float(t), 1)))
            return
        if self.mode == 'under':
            self.do_under(state, a, t)
            return
        if self.mode == 'go_scan':
            if self.fly_to(state, a, self.goal):
                self.mode, self.scan, self.spin_at = ('scan', None, xy.copy())
                self.scan_from.append(xy.copy())
                self.scan_done[:] = False
            return
        if self.mode == 'glance':
            if self.glance is None:
                self.mode = 'next'
            else:
                self.do_glance(state, a, t)
            return
        if self.mode == 'scan':
            if self.scan_since is not None and t - self.scan_since >= SCAN_REPLAN_S and (self.zoom_wait is None) and (self.pending is None):
                self.scan, self.mode = (None, 'next')
                self.hold(state, a, self.spin_at)
                return
            self.do_scan(state, a, t)
            return
        if self.mode == 'home':
            at_dock = self.fly_to(state, a, np.zeros(2), mask='flyable', near=1.5)
            if at_dock and float(np.hypot(*state[4:6])) < 0.6:
                self.press(a, I_RETURN)
            return
        self.hover(state, a)

    def scan_target(self, xy):
        m = self.maps
        if self.zooms_left <= SCAN_KEEP_ZOOMS:
            return None
        todo = ~m.cleared & m.can_hold & ~self.scan_done
        if not todo.any():
            return None
        d = np.hypot(m.xy[..., 0] - xy[0], m.xy[..., 1] - xy[1])
        todo &= (d >= 6.0) & (d <= 42.0)
        if not todo.any():
            return None
        cells = np.argwhere(todo)
        vis = self.sight_from(np.array([xy[0], xy[1], CRUISE_M]), m.xy[todo])
        cells = cells[vis]
        if not len(cells):
            return None
        dd = d[cells[:, 0], cells[:, 1]]
        return tuple((int(v) for v in cells[int(np.argmin(dd))]))

    def scan_place(self, dist, xy):
        m = self.maps
        todo = ~m.cleared & m.can_hold
        if not todo.any() or self.zooms_left <= SCAN_KEEP_ZOOMS:
            return None
        tp = m.xy[todo]
        ok = m.allowed() & np.isfinite(dist)
        ok[::1, ::1] &= (np.arange(m.shape[0])[:, None] % 4 == 0) & (np.arange(m.shape[1])[None, :] % 4 == 0)
        for sx, sy in self.scan_from + [xy]:
            ok &= np.hypot(m.xy[..., 0] - sx, m.xy[..., 1] - sy) > 4.0
        best, best_rate = (None, 0.0)
        for c in np.argwhere(ok):
            p = m.xy[c[0], c[1]]
            d = np.hypot(tp[:, 0] - p[0], tp[:, 1] - p[1])
            reach = (d >= 6.0) & (d <= 40.0)
            if not reach.any():
                continue
            n = int(self.sight_from(np.array([p[0], p[1], CRUISE_M]), tp[reach]).sum())
            rate = n / (dist[c[0], c[1]] / MAX_MPS + 4.0)
            if n >= 2 and rate > best_rate:
                best, best_rate = (p.copy(), rate)
        return best

    def do_scan(self, state, a, t):
        m = self.maps
        xy = state[POS][:2]
        sc = self.scan
        if sc is None or m.cleared[sc['cell']] or t - sc['since'] > SCAN_GIVE_UP_S:
            if sc is not None and (not m.cleared[sc['cell']]):
                self.scan_done[sc['cell']] = True
            cell = self.scan_target(xy) if self.zoom_wait is None else None
            if cell is None:
                if self.zoom_wait is None:
                    self.scan, self.mode = (None, 'next')
                self.hold(state, a, self.spin_at)
                return
            self.scan = sc = {'cell': cell, 'since': t, 'aimed': None, 'at': xy.copy()}
        tgt = m.xy[sc['cell']]
        g = float(self.ground_at(tgt)) + 0.9
        d = tgt - xy
        err = self.steer(a, state, math.degrees(math.atan2(d[0], d[1])))
        cam_h = float(state[2]) - CAMERA_BELOW_M
        tilt = -math.degrees(math.atan2(cam_h - g, max(float(np.hypot(*d)), 0.5)))
        self.tilt(a, tilt)
        self.hold(state, a, sc['at'])
        aimed = abs(err) < AIM_TOL_DEG and abs(float(state[TILT]) - tilt) < AIM_TOL_DEG and (abs(self.yaw_rate()) < 4.0)
        sc['aimed'] = (sc['aimed'] if sc['aimed'] is not None else t) if aimed else None
        if aimed and t - sc['aimed'] >= SCAN_AIM_S and (t - float(state[FRAME_AGE]) >= sc['aimed'] + 0.05) and (float(np.hypot(*state[4:6])) < 0.3) and (self.zoom_wait is None) and (self.pending is None) and (state[ZOOMS_LEFT] > SCAN_KEEP_ZOOMS) and (self.held[I_ZOOM] <= 0.5) and (not GUARD or self.guard_zoom()):
            slant = float(np.linalg.norm(np.array([d[0], d[1], cam_h - g])))
            lens = 7 if slant > 22.0 else 3
            a[I_ZOOM], a[I_LENS] = (1.0, 1.0 if lens == 7 else 0.0)
            a[I_ZCX], a[I_ZCY], a[I_ZW], a[I_ZH] = (0.5, 0.5, 0.05, 0.1)
            self.zoom_wait = {'t': t, 'track': None, 'lens': lens, 'cam': self.camera_at(t - float(state[FRAME_AGE])), 'scan': True}

    def look_scan(self, image, zw):
        m = self.maps
        cam, focal = (zw['cam'], ZOOM_F[zw['lens']])
        before = [(x, np.asarray(x['xy'], float).copy()) for x in self.tracks]
        spots = []
        for x0, y0, x1, y1, s in self.boxes('zoom', image):
            if s < ZOOM_SCORE2 or max(x1 - x0, y1 - y0) < ZOOM_MIN_PX:
                continue
            if self.pin_owner(cam, (x0, y0, x1, y1), focal=focal, t=self.hist[-1][0] if self.hist else None) is not None:
                continue
            ray = self.pixel_ray(cam, *self.foot(x0, y0, x1, y1), focal=focal)
            q = self.on_ground(cam[0], ray)
            if q is None or np.hypot(q[0], q[1]) < DOCK_KEEP_M:
                continue
            spot = m.stand_spot(q[:2])
            if spot is None:
                continue
            spots.append(np.asarray(spot, float).copy())
            tr = self.track_of(spot)
            tr['rays'] = (tr.get('rays', []) + [(cam[0].copy(), ray, (max(x1 - x0, y1 - y0) * WIDE_F / focal) ** 2 * 4.0)])[-10:]
            tr['n'] += 2
            tr['zoomed'] = True
            self.place(tr)
        self.merge()
        self.sync_people()
        self.mark_seen(cam, zoom_focal=focal)
        gt = zw.get('glance')
        if gt is not None:
            here = np.asarray(cam[0][:2], float).copy()
            live = next((x for x in self.tracks if x is gt), None) or self.track_of(gt['xy'], make=False)
            others = [p for x, p in before if x is not gt]
            shown = any((np.hypot(*q - gt['xy']) <= 3.0 and all((np.hypot(*q - gt['xy']) <= np.hypot(*q - p) for p in others)) for q in spots))
            if live is not None:
                live['glances'] = live.get('glances', 0) + 1
                if shown:
                    live['zoomed'], live['weak'] = (True, False)
                    self.leg_ids.discard(live['id'])
                else:
                    apart = all((np.hypot(*here - g_) >= 10.0 for g_ in live.get('glance_from', [])))
                    live['glance_empty'] = live.get('glance_empty', 0) + (1 if apart else 0)
                    if live['n'] < 3 and (live.get('weak') or live['glance_empty'] >= 2):
                        live['dead'] = True
                        if not (self.target is not None and self.target.get('track') is live):
                            self.tracks = [x for x in self.tracks if x is not live]
                            self.sync_people()
                live['glance_from'] = live.get('glance_from', []) + [here]
        if self.scan is not None:
            self.scan_done[self.scan['cell']] = True
            self.scan['since'] = -1000000000.0

    @staticmethod
    def colour_tilt(hag):
        return float(np.clip(SPIN_TILT_DEG * (max(hag, 1.0) / CRUISE_M) ** 0.35, -60.0, -35.0))

    def spin_sees(self, eye, pts, g, thermal, tilt):
        d = np.hypot(pts[:, 0] - eye[0], pts[:, 1] - eye[1])
        dz = eye[2] - g
        dep = np.degrees(np.arctan2(dz, np.maximum(d, 0.001)))
        focal, half_v, pix = (THERMAL_F, 256.0, THERMAL_CLEAR_PIX_M) if thermal else (WIDE_F, 240.0, CLEAR_PIX_M)
        half = math.degrees(math.atan(half_v / focal)) - 1.0
        head = np.degrees(np.arctan2(dz - BODY_TOP_M, np.maximum(d, 0.001)))
        size = np.hypot(d, dz) / focal / np.sqrt(np.maximum(np.sin(np.radians(np.clip(dep, 0.5, 90.0))), 0.001))
        return (dz > BODY_TOP_M + 0.5) & (dep <= -tilt + half) & (head >= -tilt - half) & (size <= 0.97 * pix)

    def thermal_view(self, eye, pts, g, vis):
        best_tilt, best = (TSPIN_TILT_DEG, np.zeros(len(pts), bool))
        for tilt in TSPIN_TILTS:
            got = vis & self.spin_sees(eye, pts, g, True, tilt)
            if got.sum() > best.sum():
                best_tilt, best = (tilt, got)
        return (best_tilt, best)

    def shade_in_reach(self, state):
        m = self.maps
        todo = m.shaded & ~m.cleared & m.can_hold
        if not todo.any():
            return (0, TSPIN_TILT_DEG)
        xy = state[POS][:2]
        pts = m.xy[todo]
        eye = np.array([xy[0], xy[1], float(state[2]) - CAMERA_BELOW_M])
        near = np.hypot(pts[:, 0] - xy[0], pts[:, 1] - xy[1]) <= 45.0
        vis = np.zeros(len(pts), bool)
        if near.any():
            vis[near] = self.sight_from(eye, pts[near])
        tilt, got = self.thermal_view(eye, pts, self.ground_at(pts), vis)
        return (int(got.sum()), tilt)

    def night_tilt(self, state):
        m = self.maps
        todo = ~m.cleared & m.can_hold
        if not todo.any():
            return TSPIN_TILT_DEG
        xy = state[POS][:2]
        pts = m.xy[todo]
        eye = np.array([xy[0], xy[1], float(state[2]) - CAMERA_BELOW_M])
        near = np.hypot(pts[:, 0] - xy[0], pts[:, 1] - xy[1]) <= 45.0
        vis = np.zeros(len(pts), bool)
        if near.any():
            vis[near] = self.sight_from(eye, pts[near])
        return self.thermal_view(eye, pts, self.ground_at(pts), vis)[0]

    def under_phase_on(self, t):
        if not (UNDER_PHASE and self.cover_field and (self.maps is not None) and len(self.maps.crowns)):
            return False
        used = sum((self.spent.get(k, 0.0) for k in ('under', 'go_under', 'climb')))
        if used >= (UNDER_BUDGET_S if self.night else UNDER_BUDGET_DAY_S):
            return False
        if t >= (UNDER_PHASE_T1 if self.night else UNDER_PHASE_T1_DAY):
            return True
        if t < (UNDER_PHASE_T0 if self.night else UNDER_PHASE_T0_DAY):
            return False
        m = self.maps
        left = float((m.can_hold & ~m.cleared).sum()) / max(float(m.can_hold.sum()), 1.0)
        return left <= UNDER_PHASE_OPEN_LEFT

    def under_cells(self):
        m = self.maps
        if self.under_seen is None:
            self.under_seen = np.zeros(m.shape, bool)
        if self.under_core is None:
            core = np.zeros(m.shape, bool)
            for cx, cy, r in m.crowns:
                core |= np.hypot(m.xy[..., 0] - cx, m.xy[..., 1] - cy) <= UNDER_CORE_SHARE * r + UNDER_CORE_PAD_M
            self.under_core = core & m.inside & (m.edge_d >= 1.5) & (np.hypot(m.xy[..., 0], m.xy[..., 1]) >= DOCK_KEEP_M)
        if UNDER_MODEL:
            if self.under_q is None:
                self.under_q = np.where(self.under_core, 1.0, 0.0)
                self.under_w = np.ones(m.shape)
                deep, own = (np.full(m.shape, np.inf), np.zeros(m.shape, int))
                for k, (cx, cy, r) in enumerate(m.crowns):
                    share = np.hypot(m.xy[..., 0] - cx, m.xy[..., 1] - cy) / max(float(r), 0.5)
                    take = share < deep
                    deep[take], own[take] = (share[take], k)
                self.under_crown = own
            return self.under_core & (self.under_q > UNDER_Q_DONE)
        return self.under_core & ~self.under_seen

    def under_p(self, pts, cells):
        # The chance that a low look from each point shows someone standing in each cell of the mask: by distance,
        # and by how deep in his crown he stands on the side looked from (see UNDER_MODEL).
        m = self.maps
        q = m.xy[cells]
        cr = np.asarray(m.crowns, float)[self.under_crown[cells]]
        v = np.asarray(pts, float).reshape(-1, 2)
        dv = v[:, None, :] - q[None, :, :]
        d = np.hypot(dv[..., 0], dv[..., 1])
        u = dv / np.maximum(d, 1e-06)[..., None]
        rel = q - cr[:, :2]
        b = (rel[None, :, :] * u).sum(-1)
        c = (rel * rel).sum(-1)[None, :] - (cr[:, 2] ** 2)[None, :]
        depth = -b + np.sqrt(np.maximum(b * b - c, 0.0))
        if UNDER_MODEL >= 2:
            p = self.sight_p(d, depth)
            p[(d < UNDER_NEAR_M) | (d > UNDER_FAR_M)] = 0.0
            return p
        p = UNDER_P_NEAR * np.where(d <= UNDER_P_FAR_M, 1.0, UNDER_P_FAR)
        p = p * np.where(depth <= UNDER_P_DEEP_M, 1.0, np.where(depth <= UNDER_P_DEEPER_M, UNDER_P_DEEP, UNDER_P_DEEPER))
        p[(d < UNDER_NEAR_M) | (d > UNDER_FAR_M)] = 0.0
        return p

    def crown_evidence(self, cam, box, focal, cv, score):
        # See UNDER_EVID: the under-crown cells this box's line of sight passes body-high over become likelier.
        m = self.maps
        if not UNDER_MODEL or UNDER_EVID <= 1.0 or m is None or not len(m.crowns) or score < UNDER_EVID_SCORE or not self.plane_ok:
            return
        self.under_cells()
        core = self.under_core
        if core is None or self.under_w is None or not core.any():
            return
        x0, y0, x1, y1 = box[:4]
        ray = self.pixel_ray(cam, (x0 + x1) / 2, (y0 + y1) / 2, focal=focal, cu=320.0, cv=cv)
        eye = np.asarray(cam[0], float)
        flat = float(np.hypot(ray[0], ray[1]))
        if flat < 0.001:
            return
        pts = m.xy[core]
        rel = pts - eye[None, :2]
        along = (rel[:, 0] * ray[0] + rel[:, 1] * ray[1]) / flat
        across = np.abs(rel[:, 0] * ray[1] - rel[:, 1] * ray[0]) / flat
        body = eye[2] + along / flat * ray[2] - self.ground_at(pts)
        hit = (along > 3.0) & (along < 45.0) & (across <= 1.0) & (body >= 0.1) & (body <= 2.0)
        if hit.any():
            w = self.under_w[core]
            fresh = hit & (w < UNDER_EVID)
            if fresh.any():
                w[hit] = UNDER_EVID
                self.under_w[core] = w
                self.log.append(('evidence', round(float(self.hist[-1][0]), 1) if self.hist else 0.0, round(float(score), 2), int(fresh.sum()), round(float(pts[hit][:, 0].mean()), 1), round(float(pts[hit][:, 1].mean()), 1)))

    def crown_suspect(self, tr, looked_from=None):
        # Someone was sighted under a crown and not confirmed (the look failed, or no viewpoint was found). The
        # cells round the sighting stay likely (UNDER_EVID), less so where the failed look would have shown him:
        # what is left is his being on the crown's far side, and the low search then looks from there.
        m = self.maps
        if not UNDER_MODEL or m is None or not len(m.crowns) or not self.crown_in(tr['xy'], 1.0):
            return
        self.under_cells()
        if self.under_q is None or self.under_w is None:
            return
        near = self.under_core & (np.hypot(m.xy[..., 0] - tr['xy'][0], m.xy[..., 1] - tr['xy'][1]) <= 2.5)
        if not near.any():
            return
        if looked_from is not None:
            self.under_q[near] = np.maximum(self.under_q[near] * (1.0 - self.under_p([np.asarray(looked_from, float)], near)[0]), 0.3)
        else:
            self.under_q[near] = np.maximum(self.under_q[near], 0.6)
        self.under_w[near] = np.maximum(self.under_w[near], UNDER_EVID)
        self.log.append(('suspect', round(float(self.hist[-1][0]), 1) if self.hist else 0.0, round(float(tr['xy'][0]), 1), round(float(tr['xy'][1]), 1), looked_from is not None, int(near.sum())))

    def under_place(self, dist, xy):
        m = self.maps
        if not len(m.crowns):
            return None
        under = self.under_cells()
        if int(under.sum()) < UNDER_MIN_CELLS and getattr(self, 'under_round', 0) + 1 < UNDER_ROUNDS and self.under_seen is not None and self.under_seen.any():
            self.under_round = getattr(self, 'under_round', 0) + 1
            self.under_seen[:] = False
            self.log.append(('under-round', self.under_round, len(self.under_from)))
            under = self.under_cells()
        if int(under.sum()) < UNDER_MIN_CELLS:
            return None
        ok = m.allowed() & np.isfinite(dist) & (m.crown_gap >= LOW_GAP_M) & (m.edge_d >= EDGE_CLEAR_M + 1.0)
        for cx, cy, r in m.crowns:
            ok &= np.hypot(m.xy[..., 0] - cx, m.xy[..., 1] - cy) >= UNDER_STAND_SHARE * r + UNDER_KEEP_M
        need = m.can_hold & ~m.cleared
        if need.any():
            ok &= ~binary_dilation(need, structure=disk(UNDER_SAFE_M / GRID_M))
        for o in self.tracks:
            ok &= np.hypot(m.xy[..., 0] - o['xy'][0], m.xy[..., 1] - o['xy'][1]) >= PERSON_CLEAR_M
        apart = UNDER_AGAIN_M if getattr(self, 'under_round', 0) else 3.0
        for sx, sy in self.under_from:
            ok &= np.hypot(m.xy[..., 0] - sx, m.xy[..., 1] - sy) > apart
        tp = m.xy[under]
        best, best_rate = (None, 0.0)
        # Every third cell each way is weighed. With UNDER_ANY_CELL, when none of those will do, the cells between
        # them are, a shifted grid at a time (each costs what the first does); a place farther than UNDER_FAR_M
        # from every cell still owed gains nothing and is not weighed; and a search that found no place is not made
        # again until the maps, the tracks or the looks have changed.
        shifts = ((0, 0), (1, 1), (2, 2), (1, 2), (2, 1)) if UNDER_ANY_CELL else ((0, 0),)
        if UNDER_ANY_CELL:
            key = (m.version, len(self.under_from), len(self.tracks), int(under.sum()), m.cell(xy))
            if getattr(self, 'under_none', None) == key:
                return None
            ok &= binary_dilation(under, structure=disk(UNDER_FAR_M / GRID_M))
        for si, sj in shifts:
            grid = ok & (np.arange(m.shape[0])[:, None] % 3 == si) & (np.arange(m.shape[1])[None, :] % 3 == sj)
            if not grid.any():
                continue
            cand = np.argwhere(grid)
            pts = m.xy[grid]
            for k0 in range(0, len(pts), 256):
                way = dist[cand[k0:k0 + 256, 0], cand[k0:k0 + 256, 1]]
                if UNDER_MODEL:
                    gain = (self.under_p(pts[k0:k0 + 256], under) * (self.under_q[under] * self.under_w[under])[None, :]).sum(axis=1)
                    rate = np.where(gain >= UNDER_MIN_GAIN, gain / (way / MAX_MPS + UNDER_COST_S), 0.0)
                else:
                    d = np.hypot(pts[k0:k0 + 256, None, 0] - tp[None, :, 0], pts[k0:k0 + 256, None, 1] - tp[None, :, 1])
                    gain = ((d >= UNDER_NEAR_M) & (d <= UNDER_FAR_M)).sum(axis=1)
                    rate = np.where(gain >= UNDER_MIN_CELLS, gain / (way / MAX_MPS + UNDER_COST_S), 0.0)
                j = int(np.argmax(rate))
                if rate[j] > best_rate:
                    best, best_rate = (cand[k0 + j], float(rate[j]))
            if best is not None:
                break
        if best is None:
            if UNDER_ANY_CELL:
                self.under_none = key
            return None
        self.under_rate = best_rate
        return m.point(best)

    def do_under(self, state, a, t):
        u, m = (self.under, self.maps)
        xy = state[POS][:2]
        if u['phase'] == 'down' and u['start'] is None and any((float(np.hypot(*np.asarray(o['xy'], float) - u['at'])) < UNDER_CHECK_M for o in self.tracks)):
            self.under_from.append(u['at'].copy())
            self.log.append(('under-off', round(float(t), 1)))
            self.under, self.mode = (None, 'next')
            return
        self.hold(state, a, u['at'])
        if UNDER_COLOUR and (not self.night):
            a[I_THERMAL] = 0.0 if UNDER_COLOUR == 2 else (1.0 if int(t * 2.0) % 2 == 0 else 0.0)
        else:
            a[I_THERMAL] = 1.0
        rise = 0.0
        if self.plane_ok:
            hd = math.radians(float(state[HEAD]))
            rise = math.degrees(math.atan(float(self.plane[1]) * math.sin(hd) + float(self.plane[2]) * math.cos(hd)))
        self.tilt(a, UNDER_TILT_DEG + float(np.clip(rise, -UNDER_SLOPE_MAX_DEG, UNDER_SLOPE_MAX_DEG)))
        gd = float(state[GROUND_D]) if state[GROUND_OK] > 0.5 else None
        if gd is None or t - u['since'] > 60.0:
            self.under_from.append(u['at'].copy())
            self.under, self.mode = (None, 'climb')
            a[2] = 1.0
            return
        a[2] = float(np.clip((UNDER_HEIGHT_M - gd) / 2.0, -1.0, 1.0)) if gd < 16.0 else -0.75
        if u['start'] is None:
            cells = self.under_cells()
            d = np.hypot(m.xy[..., 0] - u['at'][0], m.xy[..., 1] - u['at'][1])
            cells &= (d >= UNDER_NEAR_M) & (d <= UNDER_FAR_M)
            if not cells.any():
                self.under_from.append(u['at'].copy())
                self.under, self.mode = (None, 'climb')
                return
            pts = m.xy[cells]
            brg = np.sort(np.degrees(np.arctan2(pts[:, 0] - u['at'][0], pts[:, 1] - u['at'][1])) % 360.0)
            gaps = np.diff(np.concatenate([brg, [brg[0] + 360.0]]))
            k = int(np.argmax(gaps))
            u['start'] = float(brg[(k + 1) % len(brg)])
            u['span'] = float(360.0 - gaps[k])
            u['cells'] = cells
            u['at0'] = np.asarray(u['at'], float).copy()
        half = 12.0
        first = u['start'] + min(half, u['span'] / 2.0)
        sweep = max(u['span'] - 2.0 * half, 0.0)
        if u['phase'] == 'down':
            err = self.steer(a, state, wrap(first + u['swept']))
            if u.get('chained') and float(np.hypot(*(u['at'] - xy))) >= 1.0:
                to_c = u['at'] - xy
                dd_c = float(np.hypot(*to_c))
                v_c = to_c / dd_c * min(UNDER_CHAIN_MPS, 0.8 * dd_c + 0.2)
                h_c = math.radians(float(state[HEAD]))
                a[0] = np.clip((v_c[0] * math.sin(h_c) + v_c[1] * math.cos(h_c)) / 5.0, -1.0, 1.0)
                a[1] = np.clip((v_c[0] * math.cos(h_c) - v_c[1] * math.sin(h_c)) / 5.0, -1.0, 1.0)
                return
            if abs(gd - UNDER_HEIGHT_M) <= 0.5 and abs(err) < 3.0 and (abs(self.yaw_rate()) < 6.0):
                u['phase'], u['t0'], u['swept0'], u['frames'] = ('pan', t, u['swept'], 0)
            return
        if u.get('hit') is not None:
            cam, box = u['hit'][:2]
            hfoc, hcv = (THERMAL_F, 256.0) if (len(u['hit']) < 3 or u['hit'][2] == 'thermal') else (WIDE_F, 240.0)
            u['hit'] = None
            x0, y0, x1, y1, sc = box[:5]
            ray = self.pixel_ray(cam, (x0 + x1) / 2, y0 + AIM_DOWN * (y1 - y0), focal=hfoc, cv=hcv)
            g = float(state[2]) - gd
            k = float(np.clip((g + 0.9 - float(cam[0][2])) / float(ray[2]), UNDER_NEAR_M, MAX_REPORT_M - 1.0)) if ray[2] < -0.02 else 12.0
            q = cam[0] + k * ray
            if STRAFE_PIN_SKIP_M > 0.0 and u.get('phase') == 'strafe' and any((o['reported'] and o.get('pin') is not None and float(np.hypot(*(np.asarray(o['pin'], float) - q[:2]))) < STRAFE_PIN_SKIP_M for o in self.tracks)):
                self.log.append(('strafe-skip', round(float(t), 1), round(float(q[0]), 1), round(float(q[1]), 1)))
                return
            if WALKER_ZONE & 4:
                c_w = m.cell(q[:2])
                if (not m.inside[c_w] and m.edge_abs[c_w] > 3.0) or ((not self.crown_in(q[:2], 1.0)) and self.walker_zone(q[:2], t) is not None):
                    self.log.append(('uhit-skip', round(float(t), 1), round(float(q[0]), 1), round(float(q[1]), 1)))
                    return
            tr = self.track_of(q[:2], new=True)
            tr['n'], tr['warm'], tr['best'], tr['weak'] = (3, True, float(sc), False)
            tr['fix'], tr['fix_g'] = (np.asarray(q[:2], float).copy(), g)
            tr['xy'] = tr['fix'].copy()
            self.visit(tr, np.asarray(xy, float).copy(), 'under')
            tg = self.target
            tg['low'], tg['down'], tg['from_under'], tg['arrived'], tg['since'] = (True, True, True, t, t)
            tg['shots'], tg['centred'], tg['sizes'], tg['blank'] = ([], None, [], 0)
            self.lay_line(tg, tr, cam, (x0, y0, x1, y1), hfoc, hcv, 'box')
            u['swept'] = max(u['swept'], min(u['swept0'] + UNDER_PAN_DPS * (t - u['t0']) - 18.0, sweep))
            u['swept'] = max(u['swept'], 0.0)
            self.mode = 'confirm'
            return
        if u['phase'] == 'strafe':
            c_ = m.xy[u['cells']].mean(axis=0) if u['cells'].any() else u['at']
            dv_ = c_ - xy
            self.steer(a, state, math.degrees(math.atan2(dv_[0], dv_[1])))
            to_ = u['at'] - xy
            dd_ = float(np.hypot(*to_))
            if dd_ > 1e-06:
                v_ = to_ / dd_ * min(UNDER_STRAFE_MPS, 0.8 * dd_ + 0.2)
                h_ = math.radians(float(state[HEAD]))
                a[0] = np.clip((v_[0] * math.sin(h_) + v_[1] * math.cos(h_)) / 5.0, -1.0, 1.0)
                a[1] = np.clip((v_[0] * math.cos(h_) - v_[1] * math.sin(h_)) / 5.0, -1.0, 1.0)
            if float(np.hypot(*(u['at'] - xy))) >= 0.7:
                return
            if u['legs']:
                u['at'] = np.asarray(u['legs'].pop(0), float).copy()
                return
            u['phase'] = 'pan'
        swept = u['swept0'] + UNDER_PAN_DPS * (t - u['t0'])
        if swept < sweep:
            a[I_TURN] = UNDER_PAN_DPS / YAW_MAX_DPS
            u['swept'] = swept
            return
        if u['frames'] < 2 and t - u['t0'] < 2.0:
            return
        if UNDER_STRAFE_M > 0.0:
            if u.get('legs') is None:
                u['legs'] = self.under_strafe_legs(u)
                if u['legs']:
                    self.log.append(('strafe', round(float(t), 1), len(u['legs'])))
            if u['legs']:
                u['phase'] = 'strafe'
                u['at'] = np.asarray(u['legs'].pop(0), float).copy()
                return
        self.under_seen |= u['cells']
        if UNDER_MODEL and self.under_q is not None and u['cells'].any():
            looked = [np.asarray(u.get('at0', u['at']), float)]
            if float(np.hypot(*(np.asarray(u['at'], float) - looked[0]))) > 1.0:
                looked.append(np.asarray(u['at'], float))
            unseen = np.prod(1.0 - self.under_p(looked, u['cells']), axis=0)
            self.under_q[u['cells']] = self.under_q[u['cells']] * unseen
        self.under_from.append(u['at'].copy())
        self.log.append(('under-done', round(float(t), 1), int(u['cells'].sum()), round(u['span']), len(u['tried'])))
        if UNDER_CHAIN_M > 0.0:
            nxt_ = self.under_chain_next(xy, t)
            if nxt_ is not None:
                self.log.append(('under-chain', round(float(t), 1), round(float(nxt_[0]), 1), round(float(nxt_[1]), 1)))
                self.under = {'at': np.asarray(nxt_, float).copy(), 'phase': 'down', 'since': t, 'swept': 0.0, 'start': None, 'span': None, 'hit': None, 'tried': [], 'chained': True}
                return
        self.under, self.mode = (None, 'climb')

    def under_strafe_legs(self, u):
        m = self.maps
        if UNDER_STRAFE_M <= 0.0 or u.get('cells') is None or not u['cells'].any() or (self.night and not UNDER_STRAFE_NIGHT):
            return []
        at = np.asarray(u['at'], float)
        c = m.xy[u['cells']].mean(axis=0)
        dv = c - at
        n = float(np.hypot(*dv))
        if n < 1.0:
            return []
        dv = dv / n
        perp = np.array([dv[1], -dv[0]])
        dist = m.reach(at)
        ok = m.allowed() & np.isfinite(dist) & (m.crown_gap >= LOW_GAP_M) & (m.edge_d >= EDGE_CLEAR_M + 1.0)
        for cx, cy, r in m.crowns:
            ok &= np.hypot(m.xy[..., 0] - cx, m.xy[..., 1] - cy) >= UNDER_STAND_SHARE * r + UNDER_KEEP_M
        need = m.can_hold & ~m.cleared
        if need.any():
            ok &= ~binary_dilation(need, structure=disk(UNDER_SAFE_M / GRID_M))
        for o in self.tracks:
            ok &= np.hypot(m.xy[..., 0] - o['xy'][0], m.xy[..., 1] - o['xy'][1]) >= PERSON_CLEAR_M

        def clear(p0, p1):
            k = max(2, int(float(np.hypot(*(p1 - p0))) / 0.5) + 1)
            return all((bool(ok[m.cell(p)]) for p in np.linspace(p0, p1, k)))
        sides = [at + s_ * UNDER_STRAFE_M * perp for s_ in (1.0, -1.0)]
        good = [p for p in sides if clear(at, p)]
        if UNDER_STRAFE_BOTH and len(good) == 2:
            return [good[0], good[1]]
        return good[:1]

    def under_chain_pick(self, xy, far_rate):
        # The place within UNDER_CHAIN_M of here that pays best for a straight low flight to it, or None when the
        # place a climb leads to (far_rate, as under_place left it) pays better or the way to none is clear. The
        # places are under_place's own; the way must keep every rule but the distance from earlier looks.
        m = self.maps
        under = self.under_cells()
        if int(under.sum()) < UNDER_MIN_CELLS:
            return None
        way_ok = m.allowed() & np.isfinite(m.reach(xy)) & (m.crown_gap >= LOW_GAP_M) & (m.edge_d >= EDGE_CLEAR_M + 1.0)
        for cx, cy, r in m.crowns:
            way_ok &= np.hypot(m.xy[..., 0] - cx, m.xy[..., 1] - cy) >= UNDER_STAND_SHARE * r + UNDER_KEEP_M
        need = m.can_hold & ~m.cleared
        if need.any():
            way_ok &= ~binary_dilation(need, structure=disk(UNDER_SAFE_M / GRID_M))
        for o in self.tracks:
            way_ok &= np.hypot(m.xy[..., 0] - o['xy'][0], m.xy[..., 1] - o['xy'][1]) >= PERSON_CLEAR_M
        d = np.hypot(m.xy[..., 0] - xy[0], m.xy[..., 1] - xy[1])
        ok = way_ok & (d <= UNDER_CHAIN_M)
        apart = UNDER_AGAIN_M if getattr(self, 'under_round', 0) else 3.0
        for sx, sy in self.under_from:
            ok &= np.hypot(m.xy[..., 0] - sx, m.xy[..., 1] - sy) > apart
        if not ok.any():
            return None
        cand, pts, far = (np.argwhere(ok), m.xy[ok], d[ok])
        gain = np.zeros(len(pts))
        tp = m.xy[under]
        for k0 in range(0, len(pts), 256):
            if UNDER_MODEL:
                gain[k0:k0 + 256] = (self.under_p(pts[k0:k0 + 256], under) * (self.under_q[under] * self.under_w[under])[None, :]).sum(axis=1)
            else:
                span = np.hypot(pts[k0:k0 + 256, None, 0] - tp[None, :, 0], pts[k0:k0 + 256, None, 1] - tp[None, :, 1])
                gain[k0:k0 + 256] = ((span >= UNDER_NEAR_M) & (span <= UNDER_FAR_M)).sum(axis=1)
        rate = np.where(gain >= (UNDER_MIN_GAIN if UNDER_MODEL else UNDER_MIN_CELLS), gain / (far / UNDER_CHAIN_MPS + UNDER_CHAIN_COST_S), 0.0)
        for j in np.argsort(-rate)[:16]:
            if rate[j] <= max(far_rate, 0.0):
                break
            place = m.point(cand[j])
            steps = max(2, int(float(far[j]) / 0.5) + 1)
            if all((bool(way_ok[m.cell(p)]) for p in np.linspace(xy, place, steps))):
                self.under_rate = float(rate[j])
                return place
        return None

    def under_chain_next(self, xy, t):
        m = self.maps
        xy = np.asarray(xy, float)
        if float(self.time_left) <= (END_SPARE_S if UNDER_LATE and GIVE_UP_LANDING else self.home_needed(xy)) + UNDER_COST_S + 10.0:
            return None
        if self.waiting(xy) or not self.under_phase_on(t):
            return None
        low = self.under_place(m.reach(xy), xy)
        if UNDER_CHAIN_PICK:
            return self.under_chain_pick(xy, self.under_rate if low is not None else 0.0)
        if low is None:
            return None
        low = np.asarray(low, float)
        if float(np.hypot(*(low - xy))) > UNDER_CHAIN_M:
            return None
        dist = m.reach(xy)
        ok = m.allowed() & np.isfinite(dist) & (m.crown_gap >= LOW_GAP_M) & (m.edge_d >= EDGE_CLEAR_M + 1.0)
        for cx, cy, r in m.crowns:
            ok &= np.hypot(m.xy[..., 0] - cx, m.xy[..., 1] - cy) >= UNDER_STAND_SHARE * r + UNDER_KEEP_M
        need = m.can_hold & ~m.cleared
        if need.any():
            ok &= ~binary_dilation(need, structure=disk(UNDER_SAFE_M / GRID_M))
        for o in self.tracks:
            ok &= np.hypot(m.xy[..., 0] - o['xy'][0], m.xy[..., 1] - o['xy'][1]) >= PERSON_CLEAR_M
        k = max(2, int(float(np.hypot(*(low - xy))) / 0.5) + 1)
        if not all((bool(ok[m.cell(p)]) for p in np.linspace(xy, low, k))):
            return None
        return low

    def look_under(self, image, cam, t_frame, kind='thermal'):
        u = self.under
        warm = self.boxes(kind, image)
        foc_, cv_ = (THERMAL_F, 256.0) if kind == 'thermal' else (WIDE_F, 240.0)
        sc_bar, px_bar = (UNDER_SCORE, UNDER_MIN_PX) if kind == 'thermal' else (UNDER_COLOUR_SCORE, UNDER_COLOUR_MIN_PX)
        if kind == 'thermal' and (not self.night):
            sc_bar = UNDER_SCORE_DAY if UNDER_SCORE_DAY > 0.0 else sc_bar
            px_bar = UNDER_MIN_PX_DAY if UNDER_MIN_PX_DAY > 0.0 else px_bar
        self.frames = (self.frames + [(float(t_frame), cam, [b[:4] for b in warm if b[4] >= HOME_BOX_SCORE], foc_, cv_)])[-300:]
        if u is None or u['phase'] not in ('pan', 'strafe') or t_frame < u.get('t0', 1e18):
            if kind == 'thermal' and any((b[4] >= THERMAL_SCORE and max(b[2] - b[0], b[3] - b[1]) >= THERMAL_WIDE_MIN_PX for b in warm)):
                self.counts['down_would'] += 1
                if DOWN_SEES:
                    self.look_thermal_wide(image, cam, warm_all=warm)
            return
        u['frames'] = u.get('frames', 0) + 1
        if TRACE:
            self.log.append(('under-frame', round(float(t_frame), 1), [(round(b[0]), round(b[1]), round(b[2]), round(b[3]), round(float(b[4]), 2)) for b in warm][:6], [(round(b[0]), round(b[1]), round(b[2]), round(b[3]), round(float(b[4]), 2), int(b[5])) for b in self.seen_all.get('thermal', []) if int(b[5]) != 0][:4]))
        best = None
        for b in warm:
            if UNDER_MODEL and (not self.beast_rival(kind, b[:4])) and (self.pin_owner(cam, b, focal=foc_, cv=cv_, t=t_frame, among=warm, flat=True) is None):
                self.crown_evidence(cam, b, foc_, cv_, float(b[4]))
            if b[4] < sc_bar or max(b[2] - b[0], b[3] - b[1]) < px_bar or self.beast_rival(kind, b[:4]):
                continue
            if self.pin_owner(cam, b, focal=foc_, cv=cv_, t=t_frame, among=warm, flat=True) is not None:
                continue
            ray = self.pixel_ray(cam, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, focal=foc_, cv=cv_)
            brg = math.degrees(math.atan2(ray[0], ray[1]))
            if STRAFE_PIN_RAY_M > 0.0 and u.get('phase') == 'strafe':
                d2_ = np.asarray(ray[:2], float)
                d2_ = d2_ / max(float(np.hypot(*d2_)), 1e-06)
                near_pin = False
                for o in self.tracks:
                    if not o['reported'] or o.get('pin') is None:
                        continue
                    v_ = np.asarray(o['pin'], float)[:2] - np.asarray(cam[0][:2], float)
                    al_ = float(v_ @ d2_)
                    if 0.0 < al_ < 30.0 and float(np.hypot(*(v_ - al_ * d2_))) < STRAFE_PIN_RAY_M:
                        near_pin = True
                        break
                if near_pin:
                    continue
            if STRAFE_PIN_DEG > 0.0 and u.get('phase') == 'strafe' and any((o['reported'] and o.get('pin') is not None and float(np.hypot(*(np.asarray(o['pin'], float)[:2] - cam[0][:2]))) < 30.0 and abs(wrap(brg - math.degrees(math.atan2(float(o['pin'][0]) - float(cam[0][0]), float(o['pin'][1]) - float(cam[0][1]))))) < STRAFE_PIN_DEG for o in self.tracks)):
                continue
            if sum((abs(wrap(brg - o)) < 5.0 for o in u['tried'])) >= UNDER_TRIES:
                continue
            if best is None or b[4] > best[1][4]:
                best = (brg, b)
        if best is not None:
            u['tried'].append(best[0])
            u['hit'] = (cam, best[1], kind)

    def keep_promise(self):
        if self.promise is not None and self.promise_live:
            lost = self.promise & ~self.maps.cleared
            if lost.any():
                self.maps.failed |= lost
        self.promise, self.promise_live = (None, False)

    def by_crown(self, eye, p):
        cr = self.maps.crowns
        if not len(cr) or not self.cover_field:
            return False
        a_, b_ = (np.asarray(eye[:2], float), np.asarray(p[:2], float))
        d = b_ - a_
        length = float(np.hypot(*d))
        if length < 1e-06:
            return False
        ks = np.arange(max(0.6 * length, length - 12.0), length + 6.0 + 1e-06, 1.0) / length
        pts = a_[None, :] + ks[:, None] * d[None, :]
        gap = np.min(np.hypot(pts[:, None, 0] - cr[None, :, 0], pts[:, None, 1] - cr[None, :, 1]) - cr[None, :, 2], axis=1)
        return bool(np.any(gap <= FROM_CROWN_M))

    def note_from(self, tr, cam, box, score, t_frame, colour=False):
        x0, y0, x1, y1 = box[:4]
        if colour:
            if score < FROM_COLOUR_SCORE or max(x1 - x0, y1 - y0) < FROM_COLOUR_PX or x0 < 3 or (y0 < 3) or (x1 > 637) or (y1 > 477):
                return
        elif score < FROM_SCORE or max(x1 - x0, y1 - y0) < FROM_MIN_PX or x0 < 3 or (y0 < 3) or (x1 > 637) or (y1 > 509):
            return
        if len(self.hist) < 3 or float(cam[0][2]) < CRUISE_M - 1.5:
            return
        (t1, p1), (t0, p0) = (self.hist[-1][:2], self.hist[-3][:2])
        if float(np.hypot(*p1[:2] - p0[:2])) > 0.6 * max(float(t1 - t0), 0.001):
            return
        old = tr.get('from')
        if old is not None and (old['score'] >= score or (colour and (not old.get('colour')))):
            return
        if colour:
            ray = self.pixel_ray(cam, (x0 + x1) / 2, y0 + AIM_DOWN * (y1 - y0))
        else:
            ray = self.pixel_ray(cam, (x0 + x1) / 2, y0 + AIM_DOWN * (y1 - y0), focal=THERMAL_F, cu=320.0, cv=256.0)
        tr['from'] = {'at': np.asarray(p1[:2], float).copy(), 'eye': np.asarray(cam[0], float).copy(), 'ray': np.asarray(ray, float).copy(), 'score': float(score), 't': float(t_frame), 'colour': bool(colour)}

    def from_ready(self, tr):
        fr = tr.get('from')
        if not (FROM_LOOK and fr is not None and (not tr.get('from_tried'))):
            return False
        m = self.maps
        under = bool(len(m.crowns)) and self.cover_field and (float(m.crown_gap[m.cell(tr['xy'])]) < LOW_CROWN_M)
        failed = tr['tried'] + tr.get('lost', 0) >= 1 and self.by_crown(fr['eye'], tr['xy'])
        return bool(under or tr.get('noview') or failed or tr.get('far_ok'))

    def side_all(self, cam, t_frame):
        m = self.maps
        tg = self.target
        tgt = tg['track'] if tg is not None and self.mode == 'confirm' else None
        u = self.under if self.mode == 'under' else None
        hit = u.get('hit') if u is not None else None
        made = False
        for x0, y0, x1, y1, s, c in self.seen_all.get('thermal', []):
            if int(c) != 0 or s < THERMAL_SCORE or max(x1 - x0, y1 - y0) < THERMAL_WIDE_MIN_PX:
                continue
            if hit is not None and box_iou((x0, y0, x1, y1), hit[1][:4]) >= 0.3:
                continue
            if self.beast_rival('thermal', (x0, y0, x1, y1)):
                continue
            if self.pin_owner(cam, (x0, y0, x1, y1), focal=THERMAL_F, cv=256.0, flat=True) is not None:
                continue
            ray = self.pixel_ray(cam, *self.foot(x0, y0, x1, y1), focal=THERMAL_F, cu=320.0, cv=256.0)
            p = self.on_ground(cam[0], ray)
            if p is None or np.hypot(p[0], p[1]) < DOCK_KEEP_M:
                continue
            spot = m.stand_spot(p[:2])
            if spot is None:
                continue
            if tgt is not None and float(np.hypot(*spot - tgt['xy'])) < SIDE_ALL_KEEP_M:
                continue
            tr = self.track_of(spot)
            if tr is tgt or tr['reported']:
                continue
            tr['rays'] = (tr.get('rays', []) + [(cam[0].copy(), ray, (max(x1 - x0, y1 - y0) * WIDE_F / THERMAL_F) ** 2)])[-10:]
            tr['n'] += 1
            tr['warm'] = True
            self.place(tr)
            made = True
        if made:
            self.merge()
            self.sync_people()

    def side_sightings(self, cam, warm, t_frame, target):
        m = self.maps
        made = False
        for x0, y0, x1, y1, s in [b[:5] for b in warm]:
            if s < FROM_SCORE or max(x1 - x0, y1 - y0) < FROM_MIN_PX or self.beast_rival('thermal', (x0, y0, x1, y1)):
                continue
            if target is not None and x0 <= 320.0 <= x1 and (y0 <= 256.0 <= y1):
                continue
            if self.pin_owner(cam, (x0, y0, x1, y1), focal=THERMAL_F, cv=256.0, among=warm, flat=True) is not None:
                continue
            ray = self.pixel_ray(cam, *self.foot(x0, y0, x1, y1), focal=THERMAL_F, cu=320.0, cv=256.0)
            p = self.on_ground(cam[0], ray)
            if p is None or np.hypot(p[0], p[1]) < DOCK_KEEP_M or (not self.by_crown(cam[0], p)):
                continue
            spot = m.stand_spot(p[:2])
            if spot is None or (target is not None and float(np.hypot(*spot - target['xy'])) < SIDE_KEEP_M):
                continue
            tr = self.track_of(spot)
            if tr is target or tr['reported']:
                continue
            tr['rays'] = (tr.get('rays', []) + [(cam[0].copy(), ray, (max(x1 - x0, y1 - y0) * WIDE_F / THERMAL_F) ** 2)])[-10:]
            tr['n'] += 1
            tr['warm'] = True
            self.place(tr)
            self.note_from(tr, cam, (x0, y0, x1, y1), s, t_frame)
            made = True
        if made:
            self.merge()
            self.sync_people()

    def look_thermal_wide(self, image, cam, warm_all=None):
        m = self.maps
        taken = {}
        if warm_all is None:
            warm_all = self.boxes('thermal', image)
        warm_now = [b[:5] for b in warm_all if b[4] >= THERMAL_SCORE and max(b[2] - b[0], b[3] - b[1]) >= THERMAL_WIDE_MIN_PX]
        if CAND_LOG:
            for b_ in warm_all:
                if not (b_[4] >= THERMAL_SCORE and max(b_[2] - b_[0], b_[3] - b_[1]) >= THERMAL_WIDE_MIN_PX):
                    self.drop_note('thermal', b_[:4], b_[4], 'score' if b_[4] < THERMAL_SCORE else 'small')
        if UNDER_MODEL:
            for b_ in warm_all:
                if self.pin_owner(cam, b_[:4], focal=THERMAL_F, cv=256.0, t=self.hist[-1][0] if self.hist else None, flat=True) is None:
                    self.crown_evidence(cam, b_, THERMAL_F, 256.0, float(b_[4]))
        at_pins = set()
        for k_, (x0, y0, x1, y1, s) in enumerate(warm_now):
            o_ = self.pin_owner(cam, (x0, y0, x1, y1), focal=THERMAL_F, cv=256.0, t=self.hist[-1][0] if self.hist else None, flat=True)
            if o_ is not None:
                at_pins.add(k_)
                taken.setdefault(o_['id'], (x0, y0, x1, y1))
        for k_, (x0, y0, x1, y1, s) in enumerate(warm_now):
            if k_ in at_pins:
                self.drop_note('thermal', (x0, y0, x1, y1), s, 'pin')
                continue
            ray = self.pixel_ray(cam, *self.foot(x0, y0, x1, y1), focal=THERMAL_F, cu=320.0, cv=256.0)
            p = self.on_ground(cam[0], ray)
            if p is None or np.hypot(p[0], p[1]) < DOCK_KEEP_M:
                self.drop_note('thermal', (x0, y0, x1, y1), s, 'no-ground' if p is None else 'dock')
                continue
            spot = m.stand_spot(p[:2])
            if spot is None and SURVEY_PLACE:
                spot = self.pull_in(cam[0], p)
            if spot is None:
                self.drop_note('thermal', (x0, y0, x1, y1), s, 'no-spot')
                continue
            near = self.track_of(spot, make=False)
            if near is not None and near['id'] in taken and (box_iou((x0, y0, x1, y1), taken[near['id']]) < MATE_IOU):
                own = min((o for o in self.tracks if not o['reported'] and o['id'] not in taken and (o is not near) and (np.hypot(*o['xy'] - spot) < SAME_M + APART_M)), key=lambda o: np.hypot(*o['xy'] - spot), default=None)
                tr = own if own is not None else self.track_of(spot, new=True)
                self.apart.add(frozenset((near['id'], tr['id'])))
            else:
                tr = near if near is not None else self.track_of(spot)
            taken.setdefault(tr['id'], (x0, y0, x1, y1))
            if tr['reported']:
                self.drop_note('thermal', (x0, y0, x1, y1), s, 'reported')
                continue
            tr['rays'] = (tr.get('rays', []) + [(cam[0].copy(), ray, (max(x1 - x0, y1 - y0) * WIDE_F / THERMAL_F) ** 2)])[-10:]
            tr['n'] += 1
            tr['warm'] = True
            self.place(tr)
            if FROM_LOOK and (not tr['reported']) and (self.feed_t is not None):
                self.note_from(tr, cam, (x0, y0, x1, y1), s, self.feed_t)
        self.merge()
        self.sync_people()

    def lapse(self):
        limit = LAPSE_M if LAPSE_M > 0.0 else LAPSE_WOULD_M
        for tr in self.tracks:
            at = tr.get('empty_at')
            if at is None or tr['reported'] or tr.get('dead') or tr.get('lapsed'):
                continue
            moved = float(np.hypot(float(tr['xy'][0]) - at[0], float(tr['xy'][1]) - at[1]))
            rose = abs(float(self.ground_at(tr['xy'])) - at[2])
            if rose > limit or moved > 2.0 * limit:
                tr['lapsed'] = True
                self.counts['lapse_would'] += 1
                if LAPSE_M > 0.0:
                    tr['empty'], tr['blank'], tr['near_failed'] = (0, False, False)
                    tr['tried'] = max(0, tr['tried'] - 1)
                    tr.pop('waited_v', None)
                    self.log.append(('lapse', round(float(self.hist[-1][0]), 1) if self.hist else 0.0, round(float(tr['xy'][0]), 1), round(float(tr['xy'][1]), 1), round(moved, 1), round(rose, 1)))

    def choose(self, xy, time_left):
        m = self.maps
        self.lapse()
        if not self.plane_ok and self.respins < RESPIN_MAX:
            self.respins += 1
            return ('respin', None, None)
        if COMPANION_RULE and self.companion_next is not None:
            c2, t2 = self.companion_next
            self.companion_next = None
            now_ = float(self.hist[-1][0]) if self.hist else 0.0
            if not c2['reported'] and (not c2.get('dead')) and any((o is c2 for o in self.tracks)) and (now_ - t2 <= COMPANION_S) and (time_left > self.home_needed(xy) + 10.0):
                c2.pop('waited_v', None)
                vp = self.visit_now(xy, [c2], 'companion')
                if vp is not None:
                    return ('confirm', vp, None)
        if EYE_RETRY and self.eye_next is not None:
            e_tr, e_vp, e_t = self.eye_next
            self.eye_next = None
            now_e = float(self.hist[-1][0]) if self.hist else 0.0
            if (not e_tr['reported']) and (not e_tr.get('dead')) and any((o is e_tr for o in self.tracks)) and now_e - e_t <= EYE_RETRY_S and time_left > self.home_needed(xy) + 15.0:
                e_tr['eye_tried'] = e_tr.get('eye_tried', 0) + 1
                e_tr['low_next'], e_tr['from_next'] = (False, False)
                self.visit(e_tr, e_vp, 'retry from an eye that saw him')
                return ('confirm', e_vp, None)
        if self.glance_pick(xy, self.tracks) is not None:
            return ('glance', None, None)
        vp = self.visit_now(xy, self.waiting(xy), 'viewpoint')
        if vp is not None:
            return ('confirm', vp, None)
        if BEAST_RULE and HORIZON_S - time_left >= BEAST_FROM_S:
            job = self.beast_pick(xy, time_left)
            if job is not None:
                self.beast_start(job[0], job[1], 'spare')
                return ('beast', job[1], None)
        dist = m.reach(xy)
        self.stop_rate = 0.0
        stop = self.best_stop(dist, xy, clear=True, least=STOP_MIN_CELLS)
        if UNDER_SEARCH and THERMAL_REPORT and len(m.crowns) and self.cover_field and (time_left > (END_SPARE_S if UNDER_LATE and GIVE_UP_LANDING else self.home_needed(xy)) + UNDER_COST_S + 10.0):
            low = self.under_place(dist, xy)
            now_ = float(self.hist[-1][0]) if self.hist else 0.0
            phase_ = self.under_phase_on(now_)
            if phase_ and low is None and TRACE:
                self.log.append(('under-none', round(now_, 1), int(self.under_cells().sum())))
            if low is not None and (stop is None or (UNDER_WEIGHT if self.night else UNDER_WEIGHT_DAY) * self.under_rate > self.stop_rate or phase_):
                self.log.append(('plan-under', round(float(self.hist[-1][0]), 1) if self.hist else 0.0, round(self.under_rate, 2), round(self.stop_rate, 2)))
                return ('go_under', low, None)
        if stop is not None:
            self.promise = self.promise_next
            return ('go', stop, None)
        if self.scan_target(xy) is not None and time_left > self.home_needed(xy) + 6.0:
            return ('scan', None, None)
        if time_left > self.home_needed(xy) + 14.0:
            spot = self.scan_place(dist, xy)
            if spot is not None:
                return ('go_scan', spot, None)
        stop = self.best_stop(dist, xy, clear=True)
        if stop is not None:
            self.promise = self.promise_next
            return ('go', stop, None)
        vp = self.visit_now(xy, self.waiting(xy, sure=False, ghosts=True), 'viewpoint')
        if vp is not None:
            return ('confirm', vp, None)
        if BEAST_RULE:
            job = self.beast_pick(xy, time_left)
            if job is not None:
                self.beast_start(job[0], job[1], 'nothing else')
                return ('beast', job[1], None)
        if time_left > self.home_needed(xy) + 15.0:
            stop = self.best_stop(dist, xy, clear=False)
            if stop is not None:
                return ('fill_go', stop, None)
        waiting = [tr for tr in self.tracks if not tr['reported'] and (not tr.get('dead')) and (tr['tried'] < 3) and (not (tr.get('weak') and (not tr.get('zoomed')) and (not tr.get('warm'))))]
        if waiting and time_left > self.home_needed(xy) + 8.0:
            return ('next', None, None)
        return ('home', None, None)

    def glance_pick(self, xy, pool):
        if NO_GLANCE:
            return None
        if not self.plane_ok or self.zooms_left <= GLANCE_KEEP_ZOOMS:
            return None
        xy = np.asarray(xy, float)
        best = None
        for tr in pool:
            if tr['reported'] or tr.get('dead') or tr['tried'] or tr.get('warm') or tr.get('zoomed'):
                continue
            if any((np.hypot(*xy - g_) < 8.0 for g_ in tr.get('glance_from', []))):
                continue
            if len(tr.get('glance_from', [])) >= GLANCE_MAX:
                continue
            if tr.get('best', 0.0) >= GLANCE_SKIP_SCORE and tr['n'] >= 3 and (not tr.get('weak')) and self.proven(tr):
                continue
            d = float(np.hypot(*tr['xy'] - xy))
            if not GLANCE_MIN_M <= d <= GLANCE_MAX_M or not self.sight(xy, tr['xy']):
                continue
            if VIEW_MIN_M <= d <= VIEW_MAX_M and (not tr.get('weak')) and self.maps.holds(xy) and (not tr.get('views')):
                continue
            if best is None or d < best[0]:
                best = (d, tr)
        return None if best is None else best[1]

    def do_glance(self, state, a, t):
        gl = self.glance
        tr = gl['track']
        xy = state[POS][:2]
        gone = tr['reported'] or tr.get('dead') or (not any((x is tr for x in self.tracks)))
        if gone or t - gl['since'] > GLANCE_GIVE_UP_S or (gl['asked'] is not None and self.zoom_wait is None):
            if gl['asked'] is None and (not gone):
                tr['glance_from'] = tr.get('glance_from', []) + [np.asarray(xy, float).copy()]
            self.mode, self.goal, self.leg = gl['back']
            self.glance = None
            self.hold(state, a, gl['at'])
            return
        g = float(self.ground_at(tr['xy'])) + 0.9
        d = tr['xy'] - xy
        err = self.steer(a, state, math.degrees(math.atan2(d[0], d[1])))
        cam_h = float(state[2]) - CAMERA_BELOW_M
        tilt = -math.degrees(math.atan2(cam_h - g, max(float(np.hypot(*d)), 0.5)))
        self.tilt(a, tilt)
        self.hold(state, a, gl['at'])
        aimed = abs(err) < AIM_TOL_DEG and abs(float(state[TILT]) - tilt) < AIM_TOL_DEG and (abs(self.yaw_rate()) < 4.0)
        gl['aimed'] = (gl['aimed'] if gl['aimed'] is not None else t) if aimed else None
        if gl['asked'] is None and aimed and (t - gl['aimed'] >= SCAN_AIM_S) and (t - float(state[FRAME_AGE]) >= gl['aimed'] + 0.05) and (float(np.hypot(*state[4:6])) < 0.3) and (self.zoom_wait is None) and (self.pending is None) and (state[ZOOMS_LEFT] >= 1) and (self.held[I_ZOOM] <= 0.5) and (not GUARD or self.guard_zoom()):
            slant = float(np.linalg.norm(np.array([d[0], d[1], cam_h - g])))
            lens = 7 if slant > 22.0 else 3
            a[I_ZOOM], a[I_LENS] = (1.0, 1.0 if lens == 7 else 0.0)
            a[I_ZCX], a[I_ZCY], a[I_ZW], a[I_ZH] = (0.5, 0.5, 0.05, 0.1)
            gl['asked'] = t
            self.zoom_wait = {'t': t, 'track': None, 'lens': lens, 'cam': self.camera_at(t - float(state[FRAME_AGE])), 'scan': True, 'glance': tr}

    def start_glance(self, tr, xy, t, back):
        self.glance = {'track': tr, 'since': t, 'aimed': None, 'asked': None, 'at': np.asarray(xy, float).copy(), 'back': back}
        self.log.append(('glance', round(float(tr['xy'][0]), 1), round(float(tr['xy'][1]), 1), round(float(t), 1)))

    def waiting(self, xy, sure=True, ghosts=False):
        if sure and self.time_left <= self.home_needed(xy) + VISIT_ALL_S:
            sure = False
        out = [tr for tr in self.tracks if not tr['reported'] and (not tr.get('dead')) and (tr['tried'] < 3) and (not (tr.get('weak') and (not tr.get('zoomed')) and (not tr.get('warm')) and (sure or tr['n'] < 3)))]
        if not ghosts:
            out = [tr for tr in out if not self.deferred(tr)]
        if sure:
            out = [tr for tr in out if tr.get('zoomed') or tr.get('warm') or (not tr.get('glance_empty'))]
        if sure and self.time_left > self.home_needed(xy) + VISIT_ALL_S:
            now = float(self.hist[-1][0]) if self.hist else 0.0
            out = [tr for tr in out if self.proven(tr) or np.hypot(*np.asarray(xy, float) - tr['born']) >= UNPROVEN_WAIT_M or now - tr.get('born_t', 0.0) >= UNPROVEN_WAIT_S]
        return out

    def visit_now(self, xy, pool, why):
        if not self.plane_ok:
            return None
        m = self.maps

        def by_still(tr):
            if tr['tried'] == 0 and (not tr.get('lost')) and any((o['reported'] and o.get('group') and (o.get('pin') is not None) and (float(np.hypot(*np.asarray(o['pin'], float) - np.asarray(tr['xy'], float))) <= STATIC_NEAR_M + 1.0) for o in self.tracks)):
                return True
            if tr['tried'] == 0 and (not tr.get('lost')) and (self.near_still(tr['xy']) is not None):
                return True
            return tr['tried'] == 1 and (not tr.get('held')) and (not tr.get('blank')) and any((o['reported'] and (o.get('still') or o.get('group')) and (o.get('pin') is not None) and (float(np.hypot(*np.asarray(o['pin'], float) - np.asarray(tr['xy'], float))) <= MATE_AGAIN_M) for o in self.tracks))

        def here(tr):
            return self.from_ready(tr) and float(np.hypot(*tr['from']['at'] - np.asarray(xy, float))) <= FROM_HERE_M

        def again(tr):
            return tr['tried'] == 1 and (not tr.get('again_done')) and by_still(tr)
        todo = [tr for tr in pool if tr.get('waited_v') != m.version or again(tr)]
        dark = bool(self.night)
        for tr in sorted(todo, key=lambda tr: (self.deferred(tr), not (self.proven(tr) or (dark and by_still(tr))), not by_still(tr), not here(tr), min(tr['tried'] + tr.get('lost', 0), 2), np.hypot(*tr['xy'] - xy)))[:4]:
            if again(tr):
                tr['again_done'] = True
            tr['waited_v'] = m.version
            vp = self.viewpoint(tr, xy)
            if vp is not None:
                self.visit(tr, vp, why)
                return vp
            self.log.append(('pick', round(float(tr['xy'][0]), 1), round(float(tr['xy'][1]), 1), 'NO VIEWPOINT'))
            if UNDER_MODEL and not tr.get('suspect_nv'):
                tr['suspect_nv'] = True
                self.crown_suspect(tr)
            if FROM_LOOK and tr.get('from') is not None and (not tr.get('from_tried')) and (not tr.get('noview')):
                tr['noview'] = 1
                vp = self.viewpoint(tr, xy)
                if vp is not None:
                    self.visit(tr, vp, why + ', from where he was seen')
                    return vp
            if EYE_VIEW and tr.get('eye_tried', 0) < EYE_TRIES:
                vp = self.eye_view(tr, xy)
                if vp is not None:
                    tr['eye_tried'] = tr.get('eye_tried', 0) + 1
                    tr['low_next'], tr['from_next'] = (False, False)
                    self.visit(tr, vp, why + ', from an eye that saw him')
                    return vp
        return None

    def eye_view(self, tr, xy):
        m = self.maps
        dist = m.reach(np.asarray(xy, float))
        best, best_c = (None, np.inf)
        for eye, _r, w in tr.get('rays', []):
            p = np.asarray(eye[:2], float)
            d_t = float(np.hypot(*p - tr['xy']))
            if d_t < EYE_MIN_M or d_t > EYE_MAX_M or not m.holds(p):
                continue
            dd = float(dist[m.cell(p)])
            if not np.isfinite(dd):
                continue
            c = dd + 0.3 * d_t
            if c < best_c:
                best, best_c = (p.copy(), c)
        return best

    def visit(self, tr, vp, why):
        self.log.append(('pick', round(float(tr['xy'][0]), 1), round(float(tr['xy'][1]), 1), why, round(float(self.hist[-1][0]), 1) if self.hist else 0.0))
        self.target = {'track': tr, 'at': vp, 'since': None, 'arrived': None, 'zooms': 0, 'lasers': [], 'looks': [], 'seen': 0, 'tlooks': [], 'tlooks_n': 0, 'last_zoom': None}
        d0 = vp - tr['xy']
        tr['views'] = tr.get('views', []) + [math.atan2(d0[1], d0[0])]
        self.target['side'] = tr['views'][-1]
        self.target['low'] = bool(tr.get('low_next'))
        self.target['far'] = not self.target['low'] and float(np.hypot(*np.asarray(vp, float) - tr['xy'])) > FAR_FROM_M
        self.target['from'] = None
        if tr.get('from_next') and tr.get('from') is not None:
            self.target['from'] = dict(tr['from'])
            self.target['low'], self.target['far'] = (False, True)
            tr['from_tried'] = tr.get('from_tried', 0) + 1
            tr['from_next'] = False
        if self.target['low']:
            tr['low_views'] = tr.get('low_views', []) + [math.atan2(d0[1], d0[0])]
            tr['low_tried'] = tr.get('low_tried', 0) + 1

    def note_beasts(self, kind, cam, t):
        m = self.maps
        rows = self.seen_all.get(kind) or []
        if m is None or not rows or self.truth is not None:
            return
        focal, cv = (THERMAL_F, 256.0) if kind == 'thermal' else (WIDE_F, 240.0)
        ppl = [r for r in rows if int(r[5]) == 0 and r[4] >= 0.3]
        used = set()
        for r in sorted(rows, key=lambda r: -float(r[4])):
            if int(r[5]) != 1 or r[4] < BEAST_SEE_SCORE or max(r[2] - r[0], r[3] - r[1]) < BEAST_SEE_PX:
                continue
            if any((box_iou(r[:4], q[:4]) >= 0.3 and q[4] >= r[4] for q in ppl)):
                continue
            ray = self.pixel_ray(cam, *self.foot(*r[:4]), focal=focal, cv=cv)
            g = self.on_ground(cam[0], ray)
            if g is None:
                continue
            xy = np.asarray(g[:2], float)
            if float(np.hypot(*xy)) < DOCK_KEEP_M:
                continue
            c = m.cell(xy)
            if not (m.inside[c] and m.edge_d[c] >= BEAST_EDGE_IN_M) or m.crown_gap[c] < -0.5:
                continue
            seen = [b for b in self.beasts if b['reported'] and b['id'] not in used]
            rb = min(seen, key=lambda b: float(np.hypot(*b['last'] - xy)), default=None)
            if rb is not None and float(np.hypot(*rb['last'] - xy)) <= BEAST_SAME_M:
                rb['last'], rb['last_t'] = (xy.copy(), float(t))
                used.add(rb['id'])
                continue
            pool = [b for b in self.beasts if not b['reported'] and (not b.get('dead')) and (b['id'] not in used)]
            b = min(pool, key=lambda b: float(np.hypot(*b['xy'] - xy)), default=None)
            if b is None or float(np.hypot(*b['xy'] - xy)) > BEAST_SAME_M:
                b = {'id': self.next_beast, 'xy': xy.copy(), 'n': 0, 'best': 0.0, 't0': float(t), 't': float(t), 'reported': False, 'tries': 0}
                self.next_beast += 1
                self.beasts.append(b)
            b['xy'], b['t'] = (xy.copy(), float(t))
            b['n'] += 1
            b['best'] = max(b['best'], float(r[4]))
            used.add(b['id'])
            if BEAST_FREE:
                self.free_check(kind, cam, t, r, b, rows)

    def free_check(self, kind, cam, t, r, b, rows):
        if b['reported'] or self.free_n >= BEAST_FREE_MOST or self.reports >= MAX_REPORTS - 10:
            return
        if r[4] < BEAST_FREE_SCORE or max(r[2] - r[0], r[3] - r[1]) < BEAST_FREE_PX:
            return
        x0, y0, x1, y1 = r[:4]
        high = 512.0 if kind == 'thermal' else 480.0
        if x0 < 3 or y0 < 3 or x1 > 637 or (y1 > high - 3):
            return
        if any((int(q[5]) == 0 and q[4] >= 0.3 and (box_iou(r[:4], q[:4]) >= 0.1) for q in rows)):
            return
        focal, cv = (THERMAL_F, 256.0) if kind == 'thermal' else (WIDE_F, 240.0)
        ray = self.pixel_ray(cam, (x0 + x1) / 2, (y0 + y1) / 2, focal=focal, cv=cv)
        if ray[2] > -0.001:
            return
        g = self.surveyed(b['xy'])
        g = float(self.ground_at(b['xy'])) if g is None else float(g)
        k = (g + BEAST_MID_M - float(cam[0][2])) / float(ray[2])
        if not 0.0 < k < 60.0:
            return
        q = cam[0] + k * ray
        spot = np.asarray(q[:2], float)
        g2 = self.surveyed(spot)
        if g2 is not None:
            k = (float(g2) + BEAST_MID_M - float(cam[0][2])) / float(ray[2])
            if not 0.0 < k < 60.0:
                return
            spot = np.asarray((cam[0] + k * ray)[:2], float)
            g = float(g2)
        across = float(np.hypot(*spot - cam[0][:2]))
        down = math.degrees(math.atan2(float(cam[0][2]) - (g + BEAST_MID_M), max(across, 0.1)))
        if down < BEAST_FREE_DOWN_DEG or float(np.hypot(across, float(cam[0][2]) - g)) > BEAST_FREE_RANGE_M:
            return
        m = self.maps
        c = m.cell(spot)
        if not (m.inside[c] and m.edge_d[c] >= BEAST_FREE_EDGE_M) or m.crown_gap[c] < 0.0 or float(np.hypot(*spot)) < DOCK_KEEP_M + 1.0:
            return
        for o in self.beasts:
            if not o['reported'] or o is b:
                continue
            near_ = min(float(np.hypot(*spot - o['pin'])), float(np.hypot(*spot - o['last'])))
            if near_ < 1.0:
                return
            if near_ < BEAST_APART_M:
                proof = False
                for r2 in rows:
                    if int(r2[5]) != 1 or r2[4] < BEAST_SEE_SCORE or box_iou(r2[:4], r[:4]) >= 0.2:
                        continue
                    ray2 = self.pixel_ray(cam, (r2[0] + r2[2]) / 2, (r2[1] + r2[3]) / 2, focal=focal, cv=cv)
                    if ray2[2] > -0.001:
                        continue
                    k2 = (g + BEAST_MID_M - float(cam[0][2])) / float(ray2[2])
                    q2 = (cam[0] + k2 * ray2)[:2]
                    if 0.0 < k2 < 80.0 and float(np.hypot(*q2 - o['last'])) <= BEAST_PROOF_M and (float(np.hypot(*q2 - spot)) >= 0.8) and (float(t) - float(o.get('last_t', -1000000000.0)) <= BEAST_PROOF_S):
                        proof = True
                if not proof:
                    return
        cand = (float(t), ((x0 + x1) / 2 / 640, (y0 + y1) / 2 / high, (x1 - x0) / 640, (y1 - y0) / high), spot, b, float(r[4]), kind, round(down, 1), round(across, 1))
        if self.free_beast is None or self.free_beast[0] != float(t) or cand[4] > self.free_beast[4]:
            self.free_beast = cand

    def free_press(self, a):
        fb = self.free_beast
        if fb is None:
            return
        if self.feed_t is None or abs(float(self.feed_t) - fb[0]) > 1e-06:
            self.free_beast = None
            return
        if self.pending is not None or fb[3]['reported'] or a[I_ZOOM] > 0.5 or (self.held[I_REPORT] > 0.5):
            return
        t_, share, spot, b, sc, kind, down, across = fb
        self.pending = ('feed', share, float(spot[0]), float(spot[1]), 'BF', 1)
        b['reported'], b['pin'], b['last'], b['last_t'] = (True, spot.copy(), spot.copy(), t_)
        self.free_n += 1
        self.free_beast = None
        self.log.append(('beast-free', round(t_, 1), b['id'], round(float(spot[0]), 2), round(float(spot[1]), 2), round(sc, 2), kind, down, across))

    def beast_place(self, b, xy):
        m = self.maps
        bxy = np.asarray(b['xy'], float)
        d_here = float(np.hypot(*xy - bxy))
        if BEAST_HERE_M[0] <= d_here <= BEAST_HERE_M[1] and m.holds(xy) and self.sight(xy, bxy):
            return (xy.copy(), 0.0)
        dist = m.reach(xy)
        ang = np.radians(np.arange(0, 360, 10.0))
        rr = np.repeat(np.array(BEAST_VIEW_M), len(ang))
        aa = np.tile(ang, len(BEAST_VIEW_M))
        pts = bxy[None, :] + rr[:, None] * np.stack([np.cos(aa), np.sin(aa)], 1)
        ij = np.clip(np.round((pts - m.low) / GRID_M).astype(int), 0, np.array(m.shape) - 1)
        d = dist[ij[:, 0], ij[:, 1]]
        ok = np.isfinite(d) & self.sight_many(pts, bxy)
        if not ok.any():
            return None
        cost = np.where(ok, d + np.abs(rr - BEAST_VIEW_M[0]), np.inf)
        k = int(np.argmin(cost))
        return (pts[k].copy(), float(d[k]))

    def beast_pick(self, xy, time_left):
        m = self.maps
        if not BEAST_LOOKS:
            return None
        if m is None or not self.plane_ok or self.zoom_wait is not None or (self.pending is not None) or (self.reports >= MAX_REPORTS):
            return None
        t = HORIZON_S - float(time_left)
        key = (m.version, len(self.beasts), int(t))
        if key == self._beast_key:
            job = self._beast_job
            return job if job is not None and (not job[0]['reported']) and (not job[0].get('dead')) else None
        self._beast_key, self._beast_job = (key, None)
        xy = np.asarray(xy, float)
        if self.waiting(xy, sure=False):
            return None
        pool = [b for b in self.beasts if not b['reported'] and (not b.get('dead')) and (b['tries'] < BEAST_TRIES) and (t - b['t'] <= BEAST_HERE_S) and (b['n'] >= 2 or b['best'] >= BEAST_REPORT_SCORE)]
        for b in sorted(pool, key=lambda b: float(np.hypot(*b['xy'] - xy)))[:3]:
            got = self.beast_place(b, xy)
            if got is None:
                continue
            vp, d = got
            if d > 0.0 and t - b['t'] > BEAST_FRESH_S:
                continue
            if float(time_left) < (d / LATE_MPS + BEAST_LOOK_S + END_SPARE_S + 1.0 if d > 0.0 else BEAST_HERE_NEED_S):
                continue
            self._beast_job = (b, vp)
            return self._beast_job
        return None

    def beast_start(self, b, vp, why):
        t = float(self.hist[-1][0]) if self.hist else 0.0
        self.btarget = {'b': b, 'at': np.asarray(vp, float).copy(), 'arrived': None, 'since': t, 'aim': None, 'aim_src': 'model', 'marks': None, 'mark_i': 0, 'shots': [], 'centred': None, 'blank': 0, 'seen': 0, 'fails': 0, 'aimed_since': None, 'last_laser': None, 'sizes': [], 'skip': []}
        self.target = None
        self.log.append(('beast-pick', round(t, 1), b['id'], round(float(b['xy'][0]), 1), round(float(b['xy'][1]), 1), why, b['n'], round(b['best'], 2), round(t - b['t'], 1), round(float(np.hypot(*np.asarray(vp, float) - self.hist[-1][1][:2])), 1) if self.hist else 0.0))

    def beast_end(self, state, a, t, why):
        bt = self.btarget
        b = bt['b']
        if why not in ('reported', 'person waits'):
            b['tries'] += 1
        if why == 'off-field':
            b['dead'] = True
        self.log.append(('beast-end', round(float(t), 1), b['id'], why, bt['seen'], bt['blank'], bt['fails'], None if bt['arrived'] is None else round(float(bt['arrived']), 1)))
        self.btarget, self.mode = (None, 'next')
        self.hover(state, a)

    def do_beast(self, state, a, t):
        bt = self.btarget
        if bt is None:
            self.mode = 'next'
            self.hover(state, a)
            return
        b = bt['b']
        xy = state[POS][:2]
        time_left = float(state[TIME_LEFT])
        end = None
        if b['reported']:
            end = 'reported'
        elif time_left < 1.0:
            end = 'clock'
        elif bt.get('known'):
            end = 'known'
        elif bt.get('off'):
            end = 'off-field'
        elif bt['arrived'] is None and t - bt['since'] > BEAST_FLY_S:
            end = 'never arrived'
        elif bt['arrived'] is None and self.waiting(xy):
            end = 'person waits'
        elif bt['arrived'] is not None and t - bt['arrived'] > BEAST_LOOK_S:
            end = 'time'
        elif bt['fails'] >= BEAST_FAILS:
            end = 'laser'
        elif bt['arrived'] is not None and bt['seen'] == 0 and (bt['blank'] >= BEAST_BLANK_N):
            end = 'nothing there'
        if end is not None and self.pending is None:
            self.beast_end(state, a, t, end)
            return
        if bt['arrived'] is None:
            if self.fly_to(state, a, bt['at']):
                bt['arrived'] = t
            return
        if bt['aim'] is None:
            g = self.surveyed(b['xy'])
            g = float(self.ground_at(b['xy'])) if g is None else float(g)
            bt['aim'] = np.array([b['xy'][0], b['xy'][1], g + 0.35])
        aim = bt['aim']
        d = aim[:2] - xy
        err = self.steer(a, state, math.degrees(math.atan2(d[0], d[1])))
        cam_h = float(state[2]) - CAMERA_BELOW_M
        tilt = -math.degrees(math.atan2(cam_h - aim[2], max(float(np.hypot(*d)) - CAMERA_FORWARD_M, 0.5)))
        self.tilt(a, tilt)
        self.hold(state, a, bt['at'])
        a[I_THERMAL] = 1.0
        still = float(np.hypot(*state[4:6])) < 0.3
        tol = AIM2_TOL_DEG if bt['aim_src'] != 'model' else AIM_TOL_DEG
        off = max(abs(err), abs(float(state[TILT]) - tilt))
        tight = off < tol and abs(self.yaw_rate()) < 3.0 and still
        if bt['aimed_since'] is None:
            if tight:
                bt['aimed_since'] = t
        elif off >= 2.0 * tol or float(np.hypot(*state[4:6])) >= 0.6:
            bt['aimed_since'], bt['shots'], bt['centred'] = (None, [], None)
        lp = state[LASER_POINT].copy()
        new = bt['last_laser'] is None or float(np.linalg.norm(lp - bt['last_laser'])) > 1e-06
        bt['last_laser'] = lp
        if new and tight and (bt['aimed_since'] is not None) and (t - bt['aimed_since'] >= LASER_SETTLE_S) and (bt['marks'] is not None) and (int(round(state[LASER_STATUS])) == 0) and (state[LASER_RANGE] > 0):
            bt['shots'] = (bt['shots'] + [(float(t), np.asarray(lp, float), int(bt['mark_i']))])[-4:]
            bt['mark_i'] = 1 - int(bt['mark_i'])
            bt['aim'], bt['aimed_since'] = (bt['marks'][bt['mark_i']], None)
        if self.pending is None and bt['centred'] is not None:
            self.beast_try(bt, t)

    def beast_ground(self, cam, box, g):
        x0, y0, x1, y1 = box[:4]
        ray = self.pixel_ray(cam, (x0 + x1) / 2, (y0 + y1) / 2, focal=THERMAL_F, cv=256.0)
        if ray[2] > -0.001:
            return None
        k = (float(g) + 0.35 - float(cam[0][2])) / float(ray[2])
        if not 0.0 < k < 150.0:
            return None
        return (cam[0] + k * ray)[:2]

    def beast_lay(self, bt, cam, box):
        x0, y0, x1, y1 = box[:4]
        g = float(bt['aim'][2]) - 0.35 if bt.get('aim') is not None else 0.0
        q = self.beast_ground(cam, box, g)
        reach = float(np.clip(np.linalg.norm(np.array([q[0], q[1], g + 0.35]) - cam[0]), 4.0, 45.0)) if q is not None else 14.0
        bt['marks'] = [cam[0] + reach * self.pixel_ray(cam, (x0 + x1) / 2, y0 + f_ * (y1 - y0), focal=THERMAL_F, cv=256.0) for f_ in bt.get('marks_set') or BEAST_MARKS]
        bt['mark_i'] = 0
        bt['aim'], bt['aim_src'] = (bt['marks'][0], 'box')
        bt['aimed_since'], bt['shots'], bt['centred'] = (None, [], None)

    def look_beast(self, cam, t_frame):
        bt = self.btarget
        if bt is None or bt['arrived'] is None or bt.get('aim') is None:
            return
        if bt['aimed_since'] is None or t_frame < bt['aimed_since']:
            return
        rows = self.seen_all.get('thermal') or []
        ppl = [r for r in rows if int(r[5]) == 0 and r[4] >= 0.3]
        cand = [r for r in rows if int(r[5]) == 1 and r[4] >= BEAST_SEE_SCORE and (max(r[2] - r[0], r[3] - r[1]) >= BEAST_SEE_PX) and (not any((box_iou(r[:4], q[:4]) >= 0.2 for q in ppl)))]
        g = float(bt['aim'][2]) - 0.35
        if bt['marks'] is not None:
            g = float(bt['marks'][0][2]) - 0.35
        known = [b_ for b_ in self.beasts if b_['reported']]

        def taken(r):
            q = self.beast_ground(cam, r, g)
            return q is not None and any((float(np.hypot(*q - b_['last'])) <= 1.0 for b_ in known))
        free = [r for r in cand if not taken(r)]
        if not cand:
            bt['blank'] += 1
            bt['centred'] = None
            return
        bt['seen'] += 1

        def where(r):
            return ((320.0 - r[0]) / max(r[2] - r[0], 1e-06), (256.0 - r[1]) / max(r[3] - r[1], 1e-06))
        on = [r for r in free if 0.15 <= where(r)[0] <= 0.85 and 0.1 <= where(r)[1] <= 0.9]
        if on and bt['aim_src'] == 'box':
            x0, y0, x1, y1, sc = max(on, key=lambda r: r[4])[:5]
            w_, h_ = (x1 - x0, y1 - y0)
            same = any((1 / 1.3 <= w_ / max(bw, 1e-09) <= 1.3 and 1 / 1.3 <= h_ / max(bh, 1e-09) <= 1.3 and (bs >= BEAST_STEADY_SCORE) for bw, bh, bs in bt['sizes']))
            bt['sizes'] = (bt['sizes'] + [(w_, h_, float(sc))])[-6:]
            cut = x0 < 3 or y0 < 3 or x1 > 637 or (y1 > 509)
            sure = sc >= BEAST_REPORT_SCORE or (sc >= BEAST_STEADY_SCORE and same)
            if cut or not sure or max(w_, h_) < BEAST_REPORT_PX:
                bt['centred'] = None
                return
            bt['centred'] = {'t': float(t_frame), 'box': (x0, y0, x1, y1), 'score': float(sc), 'cam': cam, 'share': ((x0 + x1) / 2 / 640, (y0 + y1) / 2 / 512, w_ / 640, h_ / 512), 'all': [r[:5] for r in cand]}
            return
        pool = on if on else free
        if not pool:
            bt['known'] = True
            return
        r = min(pool, key=lambda r: math.hypot((r[0] + r[2]) / 2 - 320.0, (r[1] + r[3]) / 2 - 256.0))
        if math.hypot((r[0] + r[2]) / 2 - 320.0, (r[1] + r[3]) / 2 - 256.0) > BEAST_AIM_PX:
            near_ = None
            if bt['aim_src'] == 'model':
                gp = [(float(np.hypot(*q - bt['b']['xy'])), k) for k, q in enumerate((self.beast_ground(cam, r_, g) for r_ in pool)) if q is not None]
                if gp and min(gp)[0] <= BEAST_FIRST_M:
                    near_ = pool[min(gp)[1]]
            if near_ is None:
                bt['blank'] += 1
                return
            r = near_
        self.beast_lay(bt, cam, r)

    def beast_try(self, bt, t):
        c = bt['centred']
        if self.feed_t is not None and abs(float(self.feed_t) - c['t']) > 1e-06:
            bt['centred'] = None
            return
        before = [s_ for s_ in bt['shots'] if s_[0] <= c['t'] - 0.6]
        after = [s_ for s_ in bt['shots'] if abs(s_[0] - c['t']) <= 0.13]
        if not after or not before:
            return
        bt['centred'] = None
        s1, m1 = (before[-1][1], before[-1][2])
        s2, m2 = (after[0][1], after[0][2])
        if m1 == m2:
            return
        hi, lo = (s1, s2) if m1 < m2 else (s2, s1)
        across, rise = (float(np.hypot(*s1[:2] - s2[:2])), float(hi[2] - lo[2]))
        body = 0.5 * (s1 + s2)
        g = self.surveyed(body[:2])
        ok = across <= BEAST_PAIR_M and rise >= BEAST_RISE_M or (across <= BEAST_STEEP_M and rise >= BEAST_STEEP * across)
        if ok and g is not None:
            ok = float(hi[2]) - float(g) >= BEAST_LOW_M and float(hi[2]) - float(g) <= BEAST_HIGH_M and (float(lo[2]) - float(g) >= -0.2)
        b = bt['b']
        if not ok:
            bt['fails'] += 1
            if rise < 0.0 and bt.get('marks_set') is None:
                bt['marks_set'] = BEAST_MARKS_LOW
            self.log.append(('beast-fail', round(float(t), 1), b['id'], round(across, 2), round(rise, 2), None if g is None else round(float(hi[2]) - float(g), 2)))
            if bt.get('marks_set') is not None and (not bt.get('lowered')):
                bt['lowered'] = True
                self.beast_lay(bt, c['cam'], c['box'])
            return
        cam = c['cam']
        look = body[:2] - cam[0][:2]
        look = look / max(float(np.hypot(*look)), 1e-06)
        spot = body[:2] + BEAST_PUSH_M * look
        m = self.maps
        cl = m.cell(spot)
        if not (m.inside[cl] and m.edge_d[cl] >= BEAST_REPORT_EDGE_M) or float(np.hypot(*spot)) < DOCK_KEEP_M + 0.5 or m.crown_gap[cl] < -0.3:
            bt['off'] = True
            return
        if float(np.hypot(*spot - b['xy'])) > 6.0 and b['n'] < 3:
            bt['fails'] += 1
            return
        for o in self.beasts:
            if not o['reported']:
                continue
            if float(np.hypot(*spot - o['pin'])) < 1.0 or float(np.hypot(*spot - o['last'])) < 1.0:
                o['last'], o['last_t'] = (spot.copy(), float(t))
                bt['known'] = True
                return
            if min(float(np.hypot(*spot - o['pin'])), float(np.hypot(*spot - o['last']))) < BEAST_APART_M:
                proof = False
                for r in c['all']:
                    if box_iou(r[:4], c['box']) >= 0.2:
                        continue
                    q = self.beast_ground(cam, r, float(body[2]) - 0.35)
                    if q is not None and float(np.hypot(*q - o['last'])) <= 2.5 and (float(np.hypot(*q - spot)) >= 0.8):
                        proof = True
                if not proof:
                    bt['known'] = True
                    return
        self.pending = ('feed', c['share'], float(spot[0]), float(spot[1]), 'BT', 1)
        b['reported'], b['pin'], b['last'], b['last_t'] = (True, spot.copy(), spot.copy(), float(t))
        self.log.append(('beast-rep', round(float(t), 1), b['id'], round(float(spot[0]), 2), round(float(spot[1]), 2), round(c['score'], 2), [round(float(v)) for v in c['box']], round(across, 2), round(rise, 2), round(float(np.linalg.norm(body - cam[0])), 1)))

    def stay_out(self, xy, time_left):
        if self.mode == 'confirm' and self.target is not None:
            return bool(time_left > LATE_SPARE_S)
        if not self.plane_ok or self.mode in ('under', 'go_under', 'climb', 'takeoff'):
            return False
        if self.late_pick(xy, time_left):
            return True
        if BEAST_RULE and self.mode == 'beast' and (self.btarget is not None):
            return bool(time_left > 1.0)
        end_ = time_left <= BEAST_END_S
        if BEAST_RULE and (end_ or not self.work_left(xy)):
            job = self.beast_pick(xy, time_left)
            if job is not None and (not end_ or float(np.hypot(*np.asarray(job[1], float) - np.asarray(xy, float))) < 0.5):
                self.beast_start(job[0], job[1], 'last seconds' if end_ else 'instead of the landing')
                self.mode, self.goal, self.leg = ('beast', job[1], None)
                self.promise, self.promise_live, self.scan, self.under = (None, False, None, None)
                return True
        return False

    def work_left(self, xy):
        m = self.maps
        if m is None or not self.plane_ok:
            return False
        if any((not tr['reported'] and (not tr.get('dead')) and (tr['tried'] < 2) and (not self.deferred(tr)) and (not (tr.get('weak') and (not tr.get('zoomed')) and (not tr.get('warm')))) for tr in self.tracks)):
            return True
        if self.mode in ('under', 'go_under', 'climb'):
            return True
        dist = m.reach(xy)
        if UNDER_SEARCH and THERMAL_REPORT and len(m.crowns) and self.cover_field and (self.under_place(dist, xy) is not None):
            return True
        return self.best_stop(dist, xy, clear=True, least=STOP_MIN_CELLS) is not None

    def late_pick(self, xy, time_left):
        m = self.maps
        if m is None or self.zoom_wait is not None or self.pending is not None:
            return False
        todo = [tr for tr in self.tracks if not tr['reported'] and (not tr.get('dead')) and (tr['tried'] < 2) and (not self.deferred(tr)) and (not (tr.get('weak') and (not tr.get('zoomed')) and (not tr.get('warm'))))]
        last = getattr(self, 'late_t2', None)
        if not todo or (last is not None and abs(last - time_left) < 1.0):
            return False
        self.late_t2 = float(time_left)
        xy = np.asarray(xy, float)
        for tr in sorted(todo, key=lambda tr: (tr['tried'], not self.proven(tr), float(np.hypot(*np.asarray(tr['xy'], float) - xy))))[:2]:
            if time_left < float(np.hypot(*np.asarray(tr['xy'], float) - xy) - 16.0) / LATE_MPS + LATE_VISIT_S + LATE_SPARE_S:
                continue
            vp = self.viewpoint(tr, xy)
            if vp is None:
                continue
            if time_left > float(np.hypot(*np.asarray(vp, float) - xy)) / LATE_MPS + LATE_VISIT_S + (4.0 if tr.get('low_next') else 0.0) + LATE_SPARE_S:
                self.visit(tr, vp, 'viewpoint, instead of the way home')
                self.mode, self.goal, self.leg = ('confirm', vp, None)
                self.promise, self.promise_live, self.scan, self.under = (None, False, None, None)
                return True
        return False

    def late_visit(self, xy, time_left):
        m = self.maps
        todo = [k for k, tr in enumerate(self.tracks) if not tr['reported'] and (not tr.get('dead')) and (tr['tried'] < 3) and (not (tr.get('weak') and (not tr.get('zoomed')) and (not tr.get('warm'))))]
        key = (m.version, tuple(todo))
        if not todo or key == self.late_key:
            return False
        self.late_key = key
        for k in sorted(todo, key=lambda k: (self.deferred(self.tracks[k]), np.hypot(*self.tracks[k]['xy'] - xy)))[:2]:
            tr = self.tracks[k]
            vp = self.viewpoint(tr, xy)
            if vp is None:
                continue
            if time_left > self.home_needed(vp) + float(np.hypot(*vp - xy)) / 2.5 + LATE_LOOK_S:
                self.visit(tr, vp, 'viewpoint, turned back from the way home')
                self.mode, self.goal, self.leg = ('confirm', vp, None)
                return True
        return False

    def best_stop(self, dist, xy, clear, least=3):
        m = self.maps
        want = ~m.cleared & ~m.failed if clear else ~m.covered
        if not want.any():
            return None
        H = CRUISE_M
        pix = CLEAR_PIX_M if clear else COVER_PIX_M
        reach = (pix * WIDE_F * math.sqrt(H)) ** (2.0 / 3.0)
        r_ground = math.sqrt(max(reach * reach - H * H, 1.0))
        k = disk(r_ground / GRID_M)
        gain = convolve(want.astype(np.float32), k.astype(np.float32), mode='constant')
        ok = m.allowed() & np.isfinite(dist)
        for sx, sy in self.stops:
            ok &= np.hypot(m.xy[..., 0] - sx, m.xy[..., 1] - sy) > 2.5
        if not ok.any():
            return None
        score = np.where(ok, gain / (dist / MAX_MPS + SPIN_FRAMES * 0.5 + 2.0), -1.0)
        if not clear:
            best = np.unravel_index(int(np.argmax(score)), score.shape)
            return m.point(best) if gain[best] >= 3.0 else None
        cand = []
        for k in np.argsort(score.ravel())[::-1][:600]:
            c = np.unravel_index(int(k), score.shape)
            if score[c] <= 0:
                break
            if all((math.hypot(c[0] - o[0], c[1] - o[1]) * GRID_M >= 4.0 for o in cand)):
                cand.append(c)
                if len(cand) >= 14:
                    break
        todo = np.argwhere(want)
        tp = m.xy[want]
        tg = self.ground_at(tp)
        sh = m.shaded[want]
        best, best_rate, best_got = (None, 0.0, None)
        for c in cand:
            p = m.xy[c]
            near = np.hypot(tp[:, 0] - p[0], tp[:, 1] - p[1]) <= 45.0
            if not near.any():
                continue
            eye = np.array([p[0], p[1], CRUISE_M - CAMERA_BELOW_M])
            vis = np.zeros(len(tp), bool)
            vis[near] = self.sight_from(eye, tp[near])
            got = vis & ~sh & self.spin_sees(eye, tp, tg, False, self.colour_tilt(float(eye[2] - self.ground_at(p))))
            _, warm = self.thermal_view(eye, tp, tg, vis & sh)
            thermal = int(warm.sum()) >= TSPIN_NEED
            if thermal:
                got = got | warm
            n = int(got.sum())
            rate = n / (dist[c] / MAX_MPS + SPIN_FRAMES * 0.5 + 2.0 + (TSPIN_S if thermal else 0.0))
            if n >= least and rate > best_rate:
                best, best_rate, best_got = (c, rate, got)
        if best is None:
            return None
        self.stop_rate = float(best_rate)
        self.promise_next = np.zeros(m.shape, bool)
        self.promise_next[todo[best_got, 0], todo[best_got, 1]] = True
        return m.point(best)

    def sight(self, a, b):
        a, b = (np.asarray(a, float), np.asarray(b, float))
        ab = b - a
        end = max(0.0, 1.0 - 1.5 / max(float(np.hypot(*ab)), 1e-06))
        for e, n, r in self.maps.crowns:
            c = np.array([e, n])
            t = float(np.clip(np.dot(c - a, ab) / max(np.dot(ab, ab), 1e-09), 0.0, end))
            if np.hypot(*a + t * ab - c) < r + 0.3:
                return False
        return True

    def sight_p(self, d, deep):
        # The sight table's chance for eyes d metres from someone with deep metres of his crown towards them.
        return SIGHT_P[np.searchsorted(SIGHT_D_M, d, side='right'), np.searchsorted(SIGHT_DEEP_M, deep, side='right')]

    def viewpoint_low_model(self, tr, xy):
        # See LOW_MODEL. The same places are allowed as in viewpoint_low (the crown gap, the edge, ground not yet
        # cleared, everyone else, another tree's trunk on the line); what differs is which of them is taken.
        m = self.maps
        xy = np.asarray(xy, float)
        dist = m.reach(xy)
        him = np.asarray(tr['xy'], float)
        d = np.hypot(m.xy[..., 0] - him[0], m.xy[..., 1] - him[1])
        ok = np.isfinite(dist) & (m.crown_gap >= LOW_GAP_M) & (m.edge_d >= EDGE_CLEAR_M + 1.0) & (d >= LOW_MODEL_M[0]) & (d <= LOW_MODEL_M[1])
        if not ok.any():
            return None
        need = m.can_hold & ~m.cleared
        if need.any():
            ok &= ~binary_dilation(need, structure=disk(LOW_SAFE_M / GRID_M))
        for o in self.tracks:
            if o is not tr:
                ok &= np.hypot(m.xy[..., 0] - o['xy'][0], m.xy[..., 1] - o['xy'][1]) >= PERSON_CLEAR_M
        if not ok.any():
            return None
        pts, dd, way = (m.xy[ok], d[ok], dist[ok])
        own = min(range(len(m.crowns)), key=lambda k: float(np.hypot(m.crowns[k][0] - him[0], m.crowns[k][1] - him[1])) - m.crowns[k][2])
        ab = him[None, :] - pts
        L2 = np.maximum((ab * ab).sum(1), 1e-09)
        free = np.ones(len(pts), bool)
        for k, (e, n, r) in enumerate(m.crowns):
            if k == own:
                continue
            c = np.array([e, n])
            t_ = np.clip(((c[None, :] - pts) * ab).sum(1) / L2, 0.0, 1.0)
            free &= np.hypot(*(pts + t_[:, None] * ab - c[None, :]).T) >= LOW_TRUNK_M
        if not free.any():
            return None
        rel = him - np.asarray(m.crowns[own][:2], float)
        u = -ab / np.sqrt(L2)[:, None]
        b = (rel[None, :] * u).sum(1)
        deep = -b + np.sqrt(np.maximum(b * b - (float(rel @ rel) - float(m.crowns[own][2]) ** 2), 0.0))
        value = self.sight_p(dd, deep) - LOW_MODEL_WAY * way
        aa = np.arctan2(pts[:, 1] - him[1], pts[:, 0] - him[0])
        if FROM_LOOK and tr.get('from') is not None:
            brg = math.atan2(float(tr['from']['at'][1] - him[1]), float(tr['from']['at'][0] - him[0]))
            value = value + 0.15 * (np.abs((np.degrees(aa - brg) + 180.0) % 360.0 - 180.0) < 30.0)
        for v in tr.get('low_views', []):
            value = value - 0.5 * (np.abs((np.degrees(aa - v) + 180.0) % 360.0 - 180.0) < 60.0)
        k = int(np.argmax(np.where(free, value, -np.inf)))
        if TRACE:
            self.log.append(('low-model', round(float(dd[k]), 1), round(float(deep[k]), 1), round(float(value[k]), 2), round(float(way[k]), 1)))
        return pts[k].copy()

    def viewpoint_low(self, tr, xy):
        if LOW_MODEL and len(self.maps.crowns):
            return self.viewpoint_low_model(tr, xy)
        m = self.maps
        xy = np.asarray(xy, float)
        dist = m.reach(xy)
        ang = np.radians(np.arange(0, 360, 10.0))
        rr = np.repeat(np.array(LOW_VIEW_M), len(ang))
        aa = np.tile(ang, len(LOW_VIEW_M))
        pts = tr['xy'][None, :] + rr[:, None] * np.stack([np.cos(aa), np.sin(aa)], 1)
        ij = np.clip(np.round((pts - m.low) / GRID_M).astype(int), 0, np.array(m.shape) - 1)
        d = dist[ij[:, 0], ij[:, 1]]
        ok = np.isfinite(d) & (m.crown_gap[ij[:, 0], ij[:, 1]] >= LOW_GAP_M) & (m.edge_d[ij[:, 0], ij[:, 1]] >= EDGE_CLEAR_M + 1.0)
        if not ok.any():
            return None
        need = m.can_hold & ~m.cleared
        if need.any():
            grown = binary_dilation(need, structure=disk(LOW_SAFE_M / GRID_M))
            ok &= ~grown[ij[:, 0], ij[:, 1]]
        for o in self.tracks:
            if o is not tr:
                ok &= np.hypot(pts[:, 0] - o['xy'][0], pts[:, 1] - o['xy'][1]) >= PERSON_CLEAR_M
        own = min(range(len(m.crowns)), key=lambda k: float(np.hypot(m.crowns[k][0] - tr['xy'][0], m.crowns[k][1] - tr['xy'][1])) - m.crowns[k][2], default=None) if len(m.crowns) else None
        ab = tr['xy'][None, :] - pts
        L2 = np.maximum((ab * ab).sum(1), 1e-09)
        for k, (e, n, r) in enumerate(m.crowns):
            if k == own:
                continue
            c = np.array([e, n])
            t_ = np.clip(((c[None, :] - pts) * ab).sum(1) / L2, 0.0, 1.0)
            ok &= np.hypot(*(pts + t_[:, None] * ab - c[None, :]).T) >= LOW_TRUNK_M
        if not ok.any():
            return None
        cost = np.where(ok, d + 2.0 * np.abs(rr - LOW_VIEW_M[0]), np.inf)
        if FROM_LOOK and tr.get('from') is not None:
            brg = math.atan2(float(tr['from']['at'][1] - tr['xy'][1]), float(tr['from']['at'][0] - tr['xy'][0]))
            cost = cost - 25.0 * (np.abs((np.degrees(aa - brg) + 180.0) % 360.0 - 180.0) < 30.0) * ok
        for v in tr.get('low_views', []):
            cost = cost + 40.0 * (np.abs((np.degrees(aa - v) + 180.0) % 360.0 - 180.0) < 60.0) * ok
        return pts[int(np.argmin(cost))].copy()

    def far_place(self, tr, dist):
        m = self.maps
        d = np.hypot(m.xy[..., 0] - tr['xy'][0], m.xy[..., 1] - tr['xy'][1])
        ok = np.isfinite(dist) & m.allowed() & (d >= VIEW_MIN_M) & (d <= FAR_REACH_M)
        if not ok.any():
            return None
        pts, dd = (m.xy[ok], d[ok])
        order = np.argsort(dd)[:300]
        vis = self.sight_many(pts[order], tr['xy'])
        if not vis.any():
            return None
        return pts[order][vis][0].copy()

    def viewpoint(self, tr, xy):
        m = self.maps
        xy = np.asarray(xy, float)
        tr['from_next'] = False
        if self.from_ready(tr):
            at = tr['from']['at']
            if float(np.hypot(*at - xy)) <= FROM_HERE_M or (m.holds(at) and bool(np.isfinite(m.reach(xy)[m.cell(at)]))):
                tr['from_next'], tr['low_next'] = (True, False)
                return at.copy()
        gap_ = float(m.crown_gap[m.cell(tr['xy'])]) if len(m.crowns) else 99.0
        if LOW_LOOK and len(m.crowns) and (tr.get('low_tried', 0) < LOW_TRIES) and (gap_ < LOW_CROWN_M or (gap_ < LOW_AFTER_M and tr.get('near_failed') and (tr.get('low_tried', 0) == 0))):
            vp = self.viewpoint_low(tr, xy)
            if vp is not None:
                tr['low_next'] = True
                return vp
        tr['low_next'] = False
        d_here = float(np.hypot(*xy - tr['xy']))
        k = float(np.clip((CRUISE_M - 0.3 - float(self.ground_at(tr['xy']))) / 9.0, 0.5, 1.0))
        rings = tuple(VIEW_M) if k > 0.85 else tuple((max(v * k, 8.0) for v in VIEW_M)) + tuple(VIEW_M)
        best_m = VIEW_BEST_M if k > 0.85 else max(VIEW_BEST_M * k, 8.0)
        side = next((o['pin_side'] for o in self.tracks if o is not tr and o['reported'] and (o.get('pin_side') is not None) and (np.hypot(*o['xy'] - tr['xy']) < PIN_NEAR_M)), None)
        if side is not None and tr.get('views') and (tr['tried'] + tr.get('lost', 0) >= 1):
            side = None
        here_ok = side is None or abs(wrap(math.degrees(math.atan2(xy[1] - tr['xy'][1], xy[0] - tr['xy'][0]) - side))) <= 45.0
        if VIEW_MIN_M <= d_here <= VIEW_MAX_M and k > 0.85 and here_ok and m.holds(xy) and self.sight(xy, tr['xy']) and (not tr.get('views')):
            return xy.copy()
        dist = m.reach(xy)
        ang = np.radians(np.arange(0, 360, 10.0))
        rr = np.repeat(np.array(rings), len(ang))
        aa = np.tile(ang, len(rings))
        pts = tr['xy'][None, :] + rr[:, None] * np.stack([np.cos(aa), np.sin(aa)], 1)
        ij = np.clip(np.round((pts - m.low) / GRID_M).astype(int), 0, np.array(m.shape) - 1)
        d = dist[ij[:, 0], ij[:, 1]]
        ok = np.isfinite(d) & self.sight_many(pts, tr['xy'])
        if not ok.any():
            if LOW_LOOK and len(m.crowns) and (gap_ < LOW_AFTER_M) and (tr.get('low_tried', 0) < LOW_TRIES):
                vp = self.viewpoint_low(tr, xy)
                if vp is not None:
                    tr['low_next'] = True
                    return vp
            rr = np.repeat(np.array(FAR_VIEW_M), len(ang))
            aa = np.tile(ang, len(FAR_VIEW_M))
            pts = tr['xy'][None, :] + rr[:, None] * np.stack([np.cos(aa), np.sin(aa)], 1)
            ij = np.clip(np.round((pts - m.low) / GRID_M).astype(int), 0, np.array(m.shape) - 1)
            d = dist[ij[:, 0], ij[:, 1]]
            ok = np.isfinite(d) & self.sight_many(pts, tr['xy'])
            if not ok.any():
                if LOW_LOOK and len(m.crowns) and (tr.get('low_tried', 0) < LOW_TRIES):
                    vp = self.viewpoint_low(tr, xy)
                    if vp is not None:
                        tr['low_next'] = True
                        return vp
                return self.far_place(tr, dist)
            best_m = FAR_VIEW_M[0]
        cost = d + 2.0 * np.abs(rr - best_m)
        cost = cost + 15.0 * (rr > VIEW_STOP_M)
        for o in self.near_still(tr['xy']) or []:
            cost = cost + 12.0 * (np.hypot(pts[:, 0] - o['pin'][0], pts[:, 1] - o['pin'][1]) > CALM_AWAY_M - 1.0)
        if side is not None:
            cost = cost + 40.0 * (np.abs((np.degrees(aa - side) + 180.0) % 360.0 - 180.0) > 45.0)
        saw = tr.get('views_saw', [])
        for v in tr.get('views', []):
            if any((abs(wrap(math.degrees(v - s))) < 1.0 for s in saw)):
                continue
            cost = cost + 40.0 * (np.abs((np.degrees(aa - v) + 180.0) % 360.0 - 180.0) < 60.0)
        for s in saw:
            cost = cost - 20.0 * (np.abs((np.degrees(aa - s) + 180.0) % 360.0 - 180.0) < 30.0)
        if FROM_LOOK and tr.get('from') is not None and tr.get('from_tried'):
            brg = math.atan2(float(tr['from']['at'][1] - tr['xy'][1]), float(tr['from']['at'][0] - tr['xy'][0]))
            cost = cost - 15.0 * (np.abs((np.degrees(aa - brg) + 180.0) % 360.0 - 180.0) < 30.0)
        cost = np.where(ok, cost, np.inf)
        return pts[int(np.argmin(cost))].copy()

    def sight_many(self, pts, b):
        ok = np.ones(len(pts), bool)
        b = np.asarray(b, float)
        ab = b[None, :] - pts
        L2 = np.maximum((ab * ab).sum(1), 1e-09)
        end = np.maximum(0.0, np.minimum(1.0 - 1.5 / np.sqrt(L2), 1.0 - UNDER_CROWN_M / CRUISE_M))
        for e, n, r in self.maps.crowns:
            c = np.array([e, n])
            t = np.clip(((c[None, :] - pts) * ab).sum(1) / L2, 0.0, end)
            ok &= np.hypot(*(pts + t[:, None] * ab - c[None, :]).T) >= r + 0.3
        return ok

    def do_confirm(self, state, a, t):
        tg = self.target
        tr = tg['track']
        xy = state[POS][:2]
        if tg['since'] is None:
            tg['since'] = t
        probing = tg.get('probe') is not None
        vf = tg.get('verify')
        if vf is not None and tg.get('homecheck') is None and (t - vf['since'] > VERIFY_S) and (self.zoom_wait is None):
            tg['verify'], vf, tr['fix'] = (None, None, None)
            tg['probed'] = False
        probing = probing or vf is not None or tg.get('homecheck') is not None or (tg.get('centred') is not None)
        spent = tg['zooms'] >= (LOOK_ZOOMS if V2_LOOK else ZOOMS_PER_VISIT) and self.zoom_wait is None and (self.pending is None) and (not probing)
        empty = tg['zooms'] >= 2 and tg['seen'] == 0 and (self.zoom_wait is None) and (tg['tlooks_n'] >= THERMAL_LOOKS) and (not probing)
        if tr['reported'] or tr.get('dead') or tg.get('no_flat') or (t - tg['since'] > CONFIRM_GIVE_UP_S) or (tg['arrived'] is not None and (not probing) and (t - tg['arrived'] > STAY_S + tg.get('grace', 0.0))) or spent or empty:
            if tg['arrived'] is not None and tg['zooms'] >= 1:
                tr['tried'] += 1
            else:
                tr['lost'] = tr.get('lost', 0) + 1
                if tr['lost'] >= LOST_TRIES:
                    tr['tried'], tr['lost'] = (tr['tried'] + 1, 0)
            if not tr['reported'] and tg['arrived'] is not None and tg['looks'] and (tg.get('side') is not None):
                tr['views_saw'] = tr.get('views_saw', []) + [tg['side']]
            if not tr['reported'] and tg['arrived'] is not None and (tg['seen'] == 0) and (tg['zooms'] >= 2):
                if self.shadow is None and (not self.proven(tr)):
                    self.hints = (self.hints + [(o[0].copy(), (o[2] - o[0]) / o[1]) for o in tr.get('obs', [])[:3]])[-9:]
                tr['empty'] = tr.get('empty', 0) + 1
                aim_ = tg.get('aim') if tg.get('aim_src') == 'model' else None
                tr['empty_at'] = (float(aim_[0]), float(aim_[1]), float(aim_[2]) - 0.8) if aim_ is not None else (float(tr['xy'][0]), float(tr['xy'][1]), float(self.ground_at(tr['xy'])))
                tr['dead'] = tr['empty'] >= 2 or self.ghost(tr)
                if tg['tlooks_n'] >= 1 and all((z in ('T-', 'none-near') for z in tg.get('zres', []))):
                    tr['blank'] = True
            if not tr['reported'] and tg['arrived'] is not None:
                tr['tlooks_past'] = (tr.get('tlooks_past', []) + list(tg['tlooks']))[-12:]
                tr['zooms_past'] = tr.get('zooms_past', 0) + tg['zooms']
                if UNDER_MODEL:
                    self.crown_suspect(tr, looked_from=xy)
            if not tr['reported'] and tg.get('from') is None and (tg['arrived'] is not None):
                tr['near_failed'] = True
                if tr.get('from_fix') and (not tr.get('far_ok')) and (tr.get('from') is not None):
                    tr['far_ok'], tr['from_tried'] = (True, 0)
            if not tr['reported'] and tg.get('from') is not None and (tg.get('from_hit') is not None) and (tr.get('fix') is None):
                tr['fix'], tr['fix_g'] = (np.asarray(tg['from_hit'][:2], float).copy(), float(tg['from_hit'][2]) - 0.6)
                self.place(tr)
            self.log.append(('end', round(float(tr['xy'][0]), 1), round(float(tr['xy'][1]), 1), 'REPORTED' if tr['reported'] else 'never arrived' if tg['arrived'] is None else f"no report: zooms {tg['zooms']} aimed {tg.get('aimed_since') is not None} zoom-results {tg.get('zres', [])}", round(float(t), 1), None if tg['arrived'] is None else round(float(tg['arrived']), 1), tg.get('zres', []) if tr['reported'] else None))
            if tg['arrived'] is not None:
                tr.pop('waited_v', None)
            if EYE_RETRY and EYE_VIEW and (not tr['reported']) and tg['arrived'] is not None and tr.get('blank') and (not tr.get('dead')) and self.crown_in(tr['xy'], EYE_RETRY_PAD) and tr.get('eye_tried', 0) < EYE_TRIES:
                vp_e = self.eye_view(tr, np.asarray(state[POS][:2], float))
                if vp_e is not None:
                    self.eye_next = (tr, vp_e, float(t))
            self.mode, self.target, self.zoom_wait = ('climb' if tg.get('low') else 'next', None, None)
            if self.under is not None and tg.get('from_under'):
                self.mode, self.under['phase'], self.under['hit'] = ('under', 'down', None)
            if tr.get('dead'):
                self.tracks = [x for x in self.tracks if x is not tr or tr['reported']]
                self.sync_people()
            self.hover(state, a)
            return
        if tg['arrived'] is None:
            if self.fly_to(state, a, tg['at'], face=tr['xy'] if FACE_TARGET_M > 0.0 else None, soft=True):
                tg['arrived'] = t
                tg['grace'] = min(1.5 * max(float(np.hypot(*state[4:6])) - 2.2, 0.0), 6.0)
            return
        if tg.get('homecheck') is not None:
            self.do_homecheck(state, a, t, tg, tr)
            return
        if V2_LOOK:
            self.do_look2(state, a, t, tg, tr)
            return
        if tg.get('probe') is not None:
            self.do_probe(state, a, t, tg, tr)
            return
        g = float(self.ground_at(tr['xy']))
        aim = np.array([tr['xy'][0], tr['xy'][1], g + 0.5])
        if tg.get('verify') is not None:
            aim = np.asarray(tg['verify']['body'], float).copy()
        d = aim[:2] - xy
        want = math.degrees(math.atan2(d[0], d[1]))
        err = self.steer(a, state, want)
        cam_h = float(state[2]) - CAMERA_BELOW_M
        tilt = -math.degrees(math.atan2(cam_h - aim[2], max(float(np.hypot(*d)), 0.5)))
        self.tilt(a, tilt)
        self.hold(state, a, tg['at'])
        vth = tg.get('verify') is not None and bool(tg['verify'].get('thermal'))
        night_turn = bool(self.night) and tg['tlooks_n'] < NIGHT_TLOOKS and (not tg.get('probed')) and (tg.get('verify') is None)
        if tg['tlooks_n'] < THERMAL_LOOKS or (tg['tlooks'] and (not tg['looks'])) or vth or night_turn:
            a[I_THERMAL] = 1.0
        if tg.get('verify') is not None and (not vth):
            a[I_THERMAL] = 0.0
        aimed = abs(err) < AIM_TOL_DEG and abs(float(state[TILT]) - tilt) < AIM_TOL_DEG and (abs(self.yaw_rate()) < 4.0)
        if not aimed:
            tg['aimed_since'] = None
        elif tg.get('aimed_since') is None:
            tg['aimed_since'] = t
        lp = state[LASER_POINT].copy()
        new_reading = tg.get('last_laser') is None or float(np.linalg.norm(lp - tg['last_laser'])) > 1e-06
        tg['last_laser'] = lp
        if aimed and tg['aimed_since'] is not None and (t - tg['aimed_since'] >= 1.1) and new_reading and (int(round(state[LASER_STATUS])) == 0) and (state[LASER_RANGE] > 0):
            if np.hypot(*lp[:2] - tr['xy']) < LASER_AGREE_M:
                tg['lasers'].append(lp)
        still = float(np.hypot(*state[4:6])) < 0.3
        if aimed and still and (tg['aimed_since'] is not None) and (t - tg['aimed_since'] >= 0.3) and (t - float(state[FRAME_AGE]) >= tg['aimed_since'] + 0.05 or t - tg['aimed_since'] >= 0.8) and (self.zoom_wait is None) and (self.pending is None) and (tg['zooms'] < ZOOMS_PER_VISIT or tg.get('verify') is not None) and (state[ZOOMS_LEFT] >= 1) and (self.held[I_ZOOM] <= 0.5) and (not GUARD or self.guard_zoom()) and (not (tg.get('zz_ready') and tg.get('last_zoom') is not None and (tg['tlooks_n'] < THERMAL_LOOKS))) and (not vth) and (not night_turn):
            slant = float(np.linalg.norm(np.array([d[0], d[1], cam_h - aim[2]])))
            far = float(np.hypot(*np.asarray(tg['at'], float) - tr['xy'])) > 22.0
            lens = 7 if slant > (22.0 if far else LENS7_FROM_M) else 3
            a[I_ZOOM], a[I_LENS] = (1.0, 1.0 if lens == 7 else 0.0)
            a[I_ZCX], a[I_ZCY], a[I_ZW], a[I_ZH] = (0.5, 0.5, 0.05, 0.1)
            tg['zooms'] += 1
            tg['last_zoom'] = None
            self.zoom_wait = {'t': t, 'track': tr, 'lens': lens, 'cam': self.camera_at(t - float(state[FRAME_AGE]))}

    def look_zoom(self, image, state):
        zw = self.zoom_wait
        self.zoom_wait = None
        if zw.get('scan'):
            self.look_scan(image, zw)
            return
        tr = zw['track']
        if tr['reported'] or self.reports >= MAX_REPORTS:
            return
        if V2_LOOK:
            self.zoom_look2(zw, image, state)
            return
        cam, focal = (zw['cam'], ZOOM_F[zw['lens']])
        best, part = (None, None)
        boxes = [b for b in self.boxes('zoom', image) if not (b[4] >= HOME_BOX_SCORE and self.pin_owner(cam, b, focal=focal, t=zw['t']) is not None)]
        rivals = []
        for x0, y0, x1, y1, s in boxes:
            if s < RIVAL_SCORE:
                continue
            q = self.spot_on(cam, self.pixel_ray(cam, *self.foot(x0, y0, x1, y1), focal=focal), tr)
            if q is not None and float(np.hypot(*q[:2] - tr['xy'])) < 2.5:
                rivals.append((x0, y0, x1, y1))
        for x0, y0, x1, y1, s in boxes:
            if s < ZOOM_SCORE2 or max(x1 - x0, y1 - y0) < ZOOM_MIN_PX:
                continue
            q = self.spot_on(cam, self.pixel_ray(cam, *self.foot(x0, y0, x1, y1), focal=focal), tr)
            if q is None:
                continue
            if y1 - y0 > 1.6 * (x1 - x0) and (y1 - y0) * float(np.linalg.norm(q - cam[0])) / focal < STANDING_MIN_M:
                continue
            d = float(np.hypot(*q[:2] - tr['xy']))
            if max(x1 - x0, y1 - y0) * float(np.linalg.norm(q - cam[0])) / focal < BODY_MIN_M:
                if d < 2.5 and self.maps.plausible(q[:2]) and (part is None or d < part[0]):
                    part = (d, (x0, y0, x1, y1))
                continue
            if d < 2.5 and self.maps.plausible(q[:2]) and (best is None or d < best[0]):
                best = (d, (x0, y0, x1, y1), q[:2], s, max(x1 - x0, y1 - y0) * float(np.linalg.norm(q - cam[0])) / focal)
        tg = self.target if self.target is not None and self.target['track'] is tr else None
        if tg is not None and tg.get('verify') is not None:
            self.look_verify(tg, tr, cam, focal, boxes, float(zw['t']))
            return
        if tg is not None:
            tg.setdefault('zres', []).append(('part' if part is not None else 'none-near') if best is None else 'edge-cut' if best[1][0] < 3 or best[1][1] < 3 or best[1][2] > 637 or (best[1][3] > 477) else 'ok')
            tg['seen'] += best is not None or part is not None
        if best is None and part is not None and (tg is not None) and (not tr.get('laser_fixed')):
            px0, py0, px1, py1 = part[1]
            tr['rays'] = tr.get('rays', []) + [(cam[0].copy(), self.pixel_ray(cam, *self.foot(px0, py0, px1, py1), focal=focal), 100000.0)]
            self.place(tr)
        if best is None or tg is None:
            return
        _, (x0, y0, x1, y1), zxy, zs, size_m = best
        self.last_size = round(float(size_m), 2)
        if x0 < 3 or y0 < 3 or x1 > 637 or (y1 > 477):
            if not tr.get('laser_fixed'):
                tr['rays'] = tr.get('rays', []) + [(cam[0].copy(), self.pixel_ray(cam, *self.foot(x0, y0, x1, y1), focal=focal), 1000000.0)]
                self.place(tr)
            return
        share = ((x0 + x1) / 2 / 640, (y0 + y1) / 2 / 480, (x1 - x0) / 640, (y1 - y0) / 480)
        agree = [q for q, _s in tg['looks'] if np.hypot(*q - zxy) < LOOKS_AGREE_M]
        sure = zs >= ZOOM_SCORE or any((_s >= ZOOM_SCORE for q, _s in tg['looks'] if np.hypot(*q - zxy) < LOOKS_AGREE_M))
        warm = [q for q in tg['tlooks'] if np.hypot(*q - zxy) < SENSES_AGREE_M]
        torn = any((box_iou((x0, y0, x1, y1), r) >= RIVAL_IOU and (not 1 / RIVAL_SIZE <= max(x1 - x0, y1 - y0) / max(r[2] - r[0], r[3] - r[1], 1e-06) <= RIVAL_SIZE) for r in rivals))
        box_ok = self.steady(tg, zxy, zs, x1 - x0, y1 - y0, torn)
        tg['looks'].append((np.asarray(zxy, float), zs))
        tg.setdefault('look_box', []).append((np.asarray(zxy, float), zs, x1 - x0, y1 - y0))
        tg['last_zoom'] = (share, np.asarray(zxy, float), cam, focal, (x0, y0, x1, y1), zs, box_ok)
        both = sum((_s >= ZZ_SCORE for q, _s in tg['looks'] if np.hypot(*q - zxy) < LOOKS_AGREE_M)) >= 2
        kind = 'TZ' if warm else 'ZZ' if agree and sure and both and ALLOW_ZZ and (tg['tlooks_n'] >= THERMAL_LOOKS) else None
        tg['zz_ready'] = bool(kind is None and agree and sure and both and ALLOW_ZZ and box_ok)
        tg['colour_ok'] = tg.get('colour_ok', False) or box_ok
        if kind is not None and (not box_ok):
            tg['zres'][-1] = 'low-box'
            kind = None
        elif kind is None:
            if agree:
                return
        if kind is None:
            tr['rays'] = tr.get('rays', []) + [(cam[0].copy(), self.pixel_ray(cam, *self.foot(x0, y0, x1, y1), focal=focal), 1000000.0)]
            self.place(tr)
            return
        lasers = tg['lasers']
        xy = np.mean(np.array(agree + [zxy]), axis=0)
        if lasers:
            lxy = np.median(np.array(lasers)[:, :2], axis=0)
            if np.hypot(*lxy - xy) < 0.8:
                xy = 0.5 * (lxy + xy)
        if LASER_ALWAYS or (self.flat_look(cam, xy) < FLAT_LOOK_DEG and (not tg.get('probed'))):
            if tg.get('probed') and LASER_ALWAYS:
                return
            tg['probe'] = {'cam': cam, 'focal': focal, 'box': (x0, y0, x1, y1), 'share': share, 'kind': kind, 'est': np.asarray(xy, float), 'hits': [], 'stage': 0, 'since': None, 'aimed': None}
            return
        self.finish_report(tr, xy, share, kind, cam)

    def beast_rival(self, kind, box):
        return any((c != 0 and sc >= BEAST_RIVAL_SCORE and (box_iou(box, (x0, y0, x1, y1)) >= BEAST_RIVAL_IOU) for x0, y0, x1, y1, sc, c in self.seen_all.get(kind, [])))

    def spot_on(self, cam, ray, tr):
        g = tr.get('fix_g')
        if g is not None and ray[2] < -0.001:
            k = (float(g) - float(cam[0][2])) / float(ray[2])
            if 0.0 < k < 150.0:
                return cam[0] + k * ray
        return self.on_ground(cam[0], ray)

    def times_at(self, body):
        out = []
        for tf, cam, boxes, focal, cv in self.frames:
            if any((self.box_holds(cam, b, body, focal=focal, cv=cv) for b in boxes)):
                out.append(tf)
        return out

    def apart_seen(self, o, body, since=None, at=None, fyb=None, now=None):
        A, B = (np.asarray(o['pin_body'], float), np.asarray(body, float))
        w = max(0.0, (float(np.hypot(*A[:2] - B[:2])) - 2.0 * HOLD_REACH_M) / WALK_MPS - 0.5)
        far_ab = float(np.hypot(*A[:2] - B[:2])) >= TOL_APART_M
        ta, tb = ([], [])
        for tf, cam, boxes, focal, cv in self.frames:
            ha = hb = False
            for b in boxes:
                a_in = self.box_holds(cam, b, A, focal=focal, cv=cv, fy0=o.get('pin_fy'), loose=far_ab)
                b_in = self.box_holds(cam, b, B, focal=focal, cv=cv, fy0=fyb, loose=far_ab)
                ha, hb = (ha or (a_in and (not b_in)), hb or (b_in and (not a_in)))
            if ha:
                ta.append(tf)
            if hb:
                tb.append(tf)
        if at and w > 0.0:
            tb = tb + [float(x) for x in at]
        if now is not None and float(np.hypot(*A[:2] - B[:2])) < APART_STALE_OK_M:
            tb = [y for y in tb if y >= float(now) - APART_FRESH_S]
        res = any((abs(x - y) <= w + 1e-06 for x in ta for y in tb))
        if not res and since is not None:
            res = any((x >= since for x in ta))
        if TRACE:
            pairs = sorted(((abs(x - y), x, y) for x in ta for y in tb))[:3]
            if res:
                self.log.append(('apart', round(float(self.hist[-1][0]), 1) if self.hist else 0, bool(res), round(float(np.hypot(*A[:2] - B[:2])), 2), round(w, 2), [round(float(v), 2) for v in A], [round(float(v), 2) for v in B], [round(x, 1) for x in ta][-8:], [round(x, 1) for x in tb][-8:], [(round(a, 2), round(b, 1), round(c, 1)) for a, b, c in pairs]))
        return res

    def crown_in(self, xy, pad=0.0):
        cr = self.maps.crowns
        return bool(len(cr)) and bool(np.any(np.hypot(cr[:, 0] - float(xy[0]), cr[:, 1] - float(xy[1])) <= cr[:, 2] + pad))

    def near_home(self, o, spot, t):
        if not NEAR_HOME_RULE or o.get('pin') is None:
            return False
        pin, spot = (np.asarray(o['pin'], float), np.asarray(spot, float))
        if float(np.hypot(*spot - pin)) < NEAR_HOME_FAR_M:
            return False
        for tf, cam, boxes, focal, cv in reversed(self.frames):
            if tf < float(t) - NEAR_HOME_S:
                break
            if tf > float(t) + 0.2:
                continue
            for b in boxes:
                ray = self.pixel_ray(cam, *self.foot(*b[:4]), focal=focal, cv=cv)
                if ray[2] > -0.001:
                    continue
                g = self.on_ground(cam[0], ray)
                if g is None:
                    continue
                q = np.asarray(g[:2], float)
                if float(np.hypot(*q - pin)) <= NEAR_HOME_M and float(np.hypot(*q - spot)) >= NEAR_HOME_APART_M:
                    self.log.append(('near-home', round(float(t), 1), o['id'], round(float(np.hypot(*spot - pin)), 1), round(float(np.hypot(*q - pin)), 1), round(float(tf), 1)))
                    return True
        return False

    def home_fresh(self, o, spot, t):
        d = float(np.hypot(*np.asarray(o['pin'], float) - np.asarray(spot, float)))
        w = max(0.8, d / WALK_MPS - 0.8)
        return any((abs(float(t) - th) <= w for th in o.get('home_ts', [float(o.get('home_t', -1000000000.0))])))

    def look_verify(self, tg, tr, cam, focal, boxes, t, kind='zoom'):
        vf = tg['verify']
        vf['tries'] += 1
        cv, high = (256.0, 512.0) if kind == 'thermal' else (240.0, 480.0)
        uv = self.project(cam, vf['body'], focal=focal, cv=cv)
        got = None
        if uv is not None:
            for x0, y0, x1, y1, s in boxes:
                if s < VERIFY_SCORE or max(x1 - x0, y1 - y0) < ZOOM_MIN_PX or x0 < 3 or (y0 < 3) or (x1 > 637) or (y1 > high - 3):
                    continue
                fx, fy = ((uv[0] - x0) / max(x1 - x0, 1e-06), (uv[1] - y0) / max(y1 - y0, 1e-06))
                if not (VERIFY_IN[0][0] <= fx <= VERIFY_IN[0][1] and VERIFY_IN[1][0] <= fy <= VERIFY_IN[1][1]):
                    continue
                if self.beast_rival(kind, (x0, y0, x1, y1)):
                    continue
                sw, sh = vf.get('size', (None, None))
                if sw is not None and s < REPORT_BOX_SCORE and (not (1 / VERIFY_SIZE <= (x1 - x0) / focal / max(sw, 1e-09) <= VERIFY_SIZE and 1 / VERIFY_SIZE <= (y1 - y0) / focal / max(sh, 1e-09) <= VERIFY_SIZE)):
                    continue
                if got is None or s > got[4]:
                    got = (x0, y0, x1, y1, s)
        if got is None:
            tg.setdefault('zres', []).append('verify-none')
            if vf['tries'] >= VERIFY_TRIES:
                tg['verify'], tr['fix'] = (None, None)
                tg['probed'] = False
                tg['looks'] = []
            return
        x0, y0, x1, y1, _s = got
        spot, body = (vf['spot'], vf['body'])
        known = [o for o in self.tracks if o is not tr and o['reported'] and (o.get('pin_body') is not None)]
        for o in known:
            d3 = float(np.linalg.norm(np.asarray(o['pin_body'], float) - body))
            inside = self.box_holds(cam, (x0, y0, x1, y1), o['pin_body'], focal=focal, cv=cv)
            if d3 < 0.35 or (inside and d3 < SAME_BODY_M):
                tg.setdefault('zres', []).append('same-body')
                o['home_t'] = max(float(o.get('home_t', -1000000000.0)), t)
                tg['verify'] = None
                tr['reported'], tr['dup'] = (True, True)
                self.tracks = [x for x in self.tracks if x is not tr]
                self.sync_people()
                return
        under_x = self.crown_in(spot, CR_PAD_M)
        need = [] if under_x else sorted((o for o in known if float(np.hypot(*o['pin'] - spot)) < WALK_ZONE_M and (not self.crown_in(o['pin'])) and (not self.near_home(o, spot, t)) and (not self.home_fresh(o, spot, t))), key=lambda o: float(np.hypot(*o['pin'] - spot)))
        if need:
            if vf.get('checked', 0) >= 2:
                tg.setdefault('zres', []).append('held')
                tg['verify'], tg['no_flat'] = (None, True)
                tr['held'] = tr.get('held', 0) + 1
                tr['held_t'] = float(self.hist[-1][0]) if self.hist else 0.0
                return
            tg.setdefault('zres', []).append('home?')
            vf['checked'] = vf.get('checked', 0) + 1
            tg['homecheck'] = {'todo': need, 'who': None, 'since': None, 'aimed': None, 'spot': np.asarray(spot, float)}
            return
        tg.setdefault('zres', []).append('verify-ok')
        share = ((x0 + x1) / 2 / 640, (y0 + y1) / 2 / high, (x1 - x0) / 640, (y1 - y0) / high)
        tg['verify'] = None
        self.finish_report(tr, spot, share, vf['kind'] + 'L', cam, image_kind='feed' if kind == 'thermal' else 'zoom', body=body)
        for bx0, by0, bx1, by1, bs in boxes:
            if bs < ZOOM_SCORE2 or max(bx1 - bx0, by1 - by0) < ZOOM_MIN_PX or box_iou((bx0, by0, bx1, by1), (x0, y0, x1, y1)) >= 0.2:
                continue
            if self.beast_rival(kind, (bx0, by0, bx1, by1)):
                continue
            ray = self.pixel_ray(cam, (bx0 + bx1) / 2, (by0 + by1) / 2, focal=focal, cv=cv)
            if ray[2] > -0.001:
                continue
            k = (float(body[2]) - float(cam[0][2])) / float(ray[2])
            q = cam[0] + k * ray
            if not 0.0 < k < 150.0 or float(np.hypot(*q[:2] - spot)) > GROUP_M + 1.5 or (not self.maps.plausible(q[:2])):
                continue
            mate = next((o for o in self.tracks if not o['reported'] and o.get('fix') is not None and (float(np.hypot(*o['fix'] - q[:2])) < 0.6)), None)
            if mate is None:
                mate = self.track_of(q[:2], new=True)
                mate['n'], mate['best'] = (3, float(bs))
            mate['fix'], mate['fix_g'], mate['zoomed'], mate['weak'] = (np.asarray(q[:2], float).copy(), float(body[2]) - 0.6, True, False)
            mate['xy'] = mate['fix'].copy()
            self.apart.add(frozenset((tr['id'], mate['id'])))
            self.log.append(('mate', round(float(q[0]), 1), round(float(q[1]), 1), round(float(bs), 2)))
        self.sync_people()

    def do_homecheck(self, state, a, t, tg, tr):
        hc = tg['homecheck']
        spot = hc['spot']
        xy = state[POS][:2]
        if NEAR_HOME_RULE:
            hc['todo'] = [o for o in hc['todo'] if not self.near_home(o, spot, t)]
        if hc.get('body') is not None:
            hc['todo'] = [o for o in hc['todo'] if not self.is_still(o) and (not self.apart_seen(o, hc['body'], since=hc.get('still_since'), at=hc.get('at'), fyb=hc.get('fyb'), now=hc['at'][0] if hc.get('at') else None))]
        else:
            hc['todo'] = [o for o in hc['todo'] if not self.home_fresh(o, spot, t)]
        if not hc['todo']:
            tg['homecheck'] = None
            if tg.get('arrived') is not None:
                tg['grace'] = max(float(tg.get('grace', 0.0)), float(t) - float(tg['arrived']) - STAY_S + HOME_GRACE_S)
            tg['centred'], tg['shots'], tg['aimed_since'] = (None, [], None)
            if tg.get('verify') is not None:
                tg['verify']['since'], tg['verify']['tries'] = (t, 0)
            self.hold(state, a, tg['at'])
            return
        o = hc['todo'][0]
        if hc['who'] is not o:
            hc['who'], hc['since'], hc['aimed'] = (o, t, None)
        aim = np.asarray(o['pin_body'], float)
        if hc.get('body') is not None and float(np.hypot(*aim[:2] - hc['body'][:2])) < 8.0 and (not (self.night and THERMAL_REPORT)):
            aim = 0.5 * (aim + hc['body'])
        d = aim[:2] - xy
        err = self.steer(a, state, math.degrees(math.atan2(d[0], d[1])))
        cam_h = float(state[2]) - CAMERA_BELOW_M
        tilt = -math.degrees(math.atan2(cam_h - aim[2], max(float(np.hypot(*d)), 0.5)))
        self.tilt(a, tilt)
        self.hold(state, a, tg['at'])
        if self.night and THERMAL_REPORT:
            a[I_THERMAL] = 1.0
        aimed = abs(err) < AIM_TOL_DEG and abs(float(state[TILT]) - tilt) < AIM_TOL_DEG and (abs(self.yaw_rate()) < 4.0)
        hc['aimed'] = (hc['aimed'] if hc['aimed'] is not None else t) if aimed else None
        if hc['aimed'] is not None and t - hc['aimed'] >= HC_AIMED_S or t - hc['since'] > HOMECHECK_S:
            o['away_t'], o['walker'] = (t, True)
            if TRACE:
                A_ = np.asarray(o['pin_body'], float)
                ta_, tb_ = ([], [])
                if hc.get('body') is not None:
                    B_ = np.asarray(hc['body'], float)
                    for tf_, cam_, boxes_, focal_, cv_ in self.frames:
                        ha_ = hb_ = False
                        for b_ in boxes_:
                            ai_, bi_ = (self.box_holds(cam_, b_, A_, focal=focal_, cv=cv_, fy0=o.get('pin_fy')), self.box_holds(cam_, b_, B_, focal=focal_, cv=cv_, fy0=hc.get('fyb')))
                            ha_, hb_ = (ha_ or (ai_ and (not bi_)), hb_ or (bi_ and (not ai_)))
                        if ha_:
                            ta_.append(round(float(tf_), 1))
                        if hb_:
                            tb_.append(round(float(tf_), 1))
                    self.log.append(('hc-why', round(float(t), 1), o['id'], ta_[-6:], tb_[-6:], None if hc.get('still_since') is None else round(float(hc['still_since']), 1), [round(float(x_), 1) for x_ in hc.get('at') or []], round(float(np.hypot(*A_[:2] - B_[:2])), 1), round(float(np.hypot(*A_[:2] - xy)), 1), round(float(np.hypot(*B_[:2] - xy)), 1)))
            tg.setdefault('zres', []).append('held:away')
            tg['homecheck'], tg['verify'], tg['centred'], tg['no_flat'] = (None, None, None, True)
            tr['held'] = tr.get('held', 0) + 1
            tr['held_t'] = float(self.hist[-1][0]) if self.hist else 0.0
            self.log.append(('held', round(float(tr['xy'][0]), 1), round(float(tr['xy'][1]), 1), o['id'], round(float(t), 1)))

    def do_look2(self, state, a, t, tg, tr):
        xy = state[POS][:2]
        cam_h = float(state[2]) - CAMERA_BELOW_M
        if tg.get('aim') is None and tg.get('from') is not None:
            fr = tg['from']
            there = np.array([tr['xy'][0], tr['xy'][1], float(self.ground_at(tr['xy'])) + 0.8])
            reach = float(np.clip(np.linalg.norm(there - fr['eye']), 6.0, 60.0))
            tg['aim'], tg['aim_src'] = (fr['eye'] + reach * fr['ray'], 'model')
            tg['shots'], tg['centred'], tg['sizes'], tg['blank'] = ([], None, [], 0)
            tg['look_t0'] = t - LAY_WIDE_S
            self.log.append(('from', round(float(t), 1), round(float(tr['xy'][0]), 1), round(float(tr['xy'][1]), 1), round(fr['score'], 2), round(reach, 1)))
        if tg.get('aim') is None:
            g = tr.get('fix_g')
            g = float(self.ground_at(tr['xy'])) if g is None else float(g)
            if tg.get('low') and state[GROUND_OK] > 0.5 and (0.5 < float(state[GROUND_D]) < 16.0):
                g = float(state[2]) - float(state[GROUND_D])
            tg['aim'], tg['aim_src'] = (np.array([tr['xy'][0], tr['xy'][1], g + 0.8]), 'model')
            tg['shots'], tg['centred'], tg['sizes'], tg['blank'] = ([], None, [], 0)
        if tg.get('low'):
            gd = float(state[GROUND_D]) if state[GROUND_OK] > 0.5 else None
            if gd is None:
                tg['low'] = False
            elif not tg.get('down') and (not tg.get('low_ok')) and any((o is not tr and float(np.hypot(*np.asarray(o['xy'], float) - np.asarray(tg['at'], float))) < UNDER_CHECK_M for o in self.tracks)):
                tg['low'] = False
                self.log.append(('low-off', round(float(t), 1)))
            elif abs(gd - LOW_HEIGHT_M) > 0.5 and (not tg.get('down')):
                tg['low_ok'] = True
                self.hold(state, a, tg['at'])
                a[2] = float(np.clip((LOW_HEIGHT_M - gd) / 2.0, -1.0, 1.0)) if gd < 16.0 else -0.75
                self.tilt(a, -12.0)
                err0 = self.steer(a, state, math.degrees(math.atan2(tr['xy'][0] - xy[0], tr['xy'][1] - xy[1])))
                tg['since'] = t
                tg['arrived'] = t
                return
            else:
                if not tg.get('down'):
                    self.log.append(('low', round(float(t), 1), round(gd, 1), round(float(np.hypot(*tr['xy'] - xy)), 1)))
                    if tg['aim_src'] == 'model':
                        tg['aim'] = np.array([tr['xy'][0], tr['xy'][1], float(state[2]) - gd + 0.8])
                        tg['shots'], tg['centred'], tg['aimed_since'] = ([], None, None)
                        tg['look_t0'] = t
                tg['down'] = True
        ws = self.wide_seen
        if TRACE and tg.get('low') and (ws is not None) and (t - ws[0] < 0.2):
            uv0 = self.project(ws[1], tg['aim'])
            self.log.append(('lowsee', round(float(t), 1), tg['aim_src'], None if uv0 is None else (round(uv0[0]), round(uv0[1])), [(round(b[0]), round(b[1]), round(b[2]), round(b[3]), round(b[4], 2)) for b in ws[2]][:6], round(float(state[TILT]), 1)))
        if tg['aim_src'] == 'model' and tg.get('from') is None and (ws is not None) and (t - ws[0] < 0.7) and (float(np.hypot(*state[4:6])) < 0.6):
            uv = self.project(ws[1], tg['aim'])
            near = [b for b in ws[2] if b[4] >= LOOK_SCORE and max(b[2] - b[0], b[3] - b[1]) >= WIDE_SMALL_PX and (not self.beast_rival('feed', b[:4])) and (self.pin_owner(ws[1], b, among=ws[2]) is None)] if uv is not None else []
            if near:
                b = min(near, key=lambda b: math.hypot((b[0] + b[2]) / 2 - uv[0], (b[1] + b[3]) / 2 - uv[1]))
                if math.hypot((b[0] + b[2]) / 2 - uv[0], (b[1] + b[3]) / 2 - uv[1]) <= (LOW_WIDE_AIM_PX if tg.get('low') else WIDE_AIM_PX):
                    self.lay_line(tg, tr, ws[1], b[:4], WIDE_F, 240.0, 'wide')
                    tg.setdefault('zres', []).append('aim-wide')
        aim = tg['aim']
        d = aim[:2] - xy
        turn = LOW_ROUND[min(tg.get('round_i', 0), len(LOW_ROUND) - 1)] if tg.get('low') and tg['aim_src'] == 'model' else 0.0
        err = self.steer(a, state, wrap(math.degrees(math.atan2(d[0], d[1])) + turn))
        tilt = -math.degrees(math.atan2(cam_h - aim[2], max(float(np.hypot(*d)) - CAMERA_FORWARD_M, 0.5)))
        self.tilt(a, tilt)
        self.hold(state, a, tg['at'])
        if tg.get('low') and tg.get('down') and (state[GROUND_OK] > 0.5):
            a[2] = float(np.clip(((UNDER_HEIGHT_M if tg.get('from_under') else LOW_HEIGHT_M) - float(state[GROUND_D])) / 2.0, -1.0, 1.0))
        seen_t = tg.get('seen_thermal', 0)
        tg.setdefault('look_t0', t)
        if THERMAL_REPORT and THERMAL_FIRST:
            lay = tg['aim_src'] == 'model' and t - tg['look_t0'] < LAY_WIDE_S and (not self.night)
            thermal = not lay and (tg['tlooks_n'] < T_FIRST_FRAMES or (seen_t > 0 and tg.get('blank_run', 0) < BLANK_RUN_N))
        elif self.night and THERMAL_REPORT:
            thermal = tg['tlooks_n'] < NIGHT_TLOOKS or seen_t > 0
        elif self.night:
            thermal = tg['tlooks_n'] < 2 and tg['zooms'] == 0
        else:
            thermal = tg['zooms'] >= 2 and tg['seen'] == 0 and (tg['tlooks_n'] < THERMAL_LOOKS) or (THERMAL_REPORT and seen_t > 0 and (tg.get('seen_zoom', 0) == 0) and (tg['zooms'] >= 2))
        tg['thermal_turn'] = bool(thermal)
        if thermal:
            a[I_THERMAL] = 1.0
        still = float(np.hypot(*state[4:6])) < 0.3
        tol = (FAR_TOL_DEG if tg.get('far') else AIM2_TOL_DEG) if tg['aim_src'] != 'model' else (AIM0_TOL_DEG if thermal else AIM_TOL_DEG)
        off = max(abs(err), abs(float(state[TILT]) - tilt))
        tight = off < tol and abs(self.yaw_rate()) < (AIM0_RATE_DPS if tg['aim_src'] == 'model' and thermal else 3.0) and still
        if tg.get('aimed_since') is None:
            if tight:
                tg['aimed_since'] = t
        elif off >= 2.0 * tol or float(np.hypot(*state[4:6])) >= 0.6:
            tg['aimed_since'] = None
            tg['shots'], tg['centred'] = ([], None)
        aimed = tight and tg.get('aimed_since') is not None
        lp = state[LASER_POINT].copy()
        new = tg.get('last_laser') is None or float(np.linalg.norm(lp - tg['last_laser'])) > 1e-06
        tg['last_laser'] = lp
        if new and aimed and (tg['aimed_since'] is not None) and (t - tg['aimed_since'] >= LASER_SETTLE_S) and (int(round(state[LASER_STATUS])) == 0) and (state[LASER_RANGE] > 0):
            tg['shots'] = (tg['shots'] + [(float(t), np.asarray(lp, float), int(tg.get('mark_i', 0)))])[-4:]
            if tg.get('from') is not None and tg['aim_src'] != 'model':
                g_lp = self.surveyed(lp[:2])
                if g_lp is not None and BODY_LOW_LEAST_M <= float(lp[2]) - float(g_lp) <= BODY_REACH_M:
                    tg['from_hit'] = np.asarray(lp, float).copy()
            if tg.get('marks') is not None and tg['aim_src'] != 'model':
                tg['mark_i'] = 1 - int(tg.get('mark_i', 0))
                tg['aim'], tg['aimed_since'] = (tg['marks'][tg['mark_i']], None)
        if self.pending is None and tg.get('centred') is not None:
            self.try_report2(tg, tr, t)
        if tg.get('homecheck') is not None or self.pending is not None or thermal:
            return
        ready = aimed and tg['aimed_since'] is not None and (t - tg['aimed_since'] >= 0.3) and (t - float(state[FRAME_AGE]) >= tg['aimed_since'] + 0.05 or t - tg['aimed_since'] >= 0.8)
        if tg['aim_src'] != 'model':
            ready = ready and len(tg['shots']) >= 1 and (tg.get('centred') is None)
        if ready and self.zoom_wait is None and (tg['zooms'] < LOOK_ZOOMS) and (state[ZOOMS_LEFT] >= 1) and (self.held[I_ZOOM] <= 0.5) and (not GUARD or self.guard_zoom()):
            slant = float(np.linalg.norm(np.array([d[0], d[1], cam_h - aim[2]])))
            lens = 7 if slant > LENS7_FROM_M else 3
            a[I_ZOOM], a[I_LENS] = (1.0, 1.0 if lens == 7 else 0.0)
            a[I_ZCX], a[I_ZCY], a[I_ZW], a[I_ZH] = (0.5, 0.5, 0.05, 0.1)
            tg['zooms'] += 1
            self.zoom_wait = {'t': t, 'track': tr, 'lens': lens, 'cam': self.camera_at(t - float(state[FRAME_AGE]))}

    def zoom_look2(self, zw, image, state):
        tr = zw['track']
        tg = self.target if self.target is not None and self.target['track'] is tr else None
        cam, focal = (zw['cam'], ZOOM_F[zw['lens']])
        t_now = float(self.hist[-1][0]) if self.hist else float(zw['t'])
        tf = max(float(zw['t']), t_now - float(state[ZOOM_AGE]))
        every = self.boxes('zoom', image)
        self.frames = (self.frames + [(float(tf), cam, [b[:4] for b in every if b[4] >= HOME_BOX_SCORE], focal, 240.0)])[-300:]
        people = [b for b in every if b[5] == 0] if every and len(every[0]) > 5 else every
        free = [b for b in every if not (b[4] >= HOME_BOX_SCORE and self.pin_owner(cam, b, focal=focal, t=tf, among=people) is not None)]
        if tg is None or tg.get('aim') is None:
            return
        tg['all_now'] = [b[:5] for b in people]
        self.read_look2(tg, tr, cam, focal, free, tf, 'zoom')

    def read_look2(self, tg, tr, cam, focal, boxes, tf, kind):
        cv, high = (256.0, 512.0) if kind == 'thermal' else (240.0, 480.0)
        least = (FAR_MIN_PX if tg.get('far') or tg.get('from_under') else TT_MIN_PX) if kind == 'thermal' else ZOOM_MIN_PX
        cands = [b for b in boxes if b[4] >= LOOK_SCORE and max(b[2] - b[0], b[3] - b[1]) >= least and (not self.beast_rival(kind, b[:4]))]
        if kind == 'thermal' and (not THERMAL_REPORT) and (not self.night):
            cands = []
        res = tg.setdefault('zres', [])
        if kind == 'thermal':
            tg['blank_run'] = 0 if cands else tg.get('blank_run', 0) + 1
        if not cands:
            res.append('T-' if kind == 'thermal' else 'none-near')
            tg['centred'] = None
            tg['blank'] = tg.get('blank', 0) + 1
            if kind == 'thermal' and tg.get('low') and (tg['aim_src'] == 'model'):
                tg['round_i'] = tg.get('round_i', 0) + 1
                tg['aimed_since'] = None
            return
        tg['seen'] += 1
        tg['seen_thermal' if kind == 'thermal' else 'seen_zoom'] = tg.get('seen_thermal' if kind == 'thermal' else 'seen_zoom', 0) + 1

        def where(b):
            return ((320.0 - b[0]) / max(b[2] - b[0], 1e-06), (cv - b[1]) / max(b[3] - b[1], 1e-06))
        if TRACE:
            self.log.append(('look', round(float(tf), 2), kind, tg['aim_src'], [(round(where(b)[0], 2), round(where(b)[1], 2), round(b[4], 2), round(b[2] - b[0]), round(b[3] - b[1])) for b in cands][:4], len(tg['shots']), None if tg.get('aimed_since') is None else round(float(tg['aimed_since']), 2)))
        on = [b for b in cands if CENTRE_IN[0][0] <= where(b)[0] <= CENTRE_IN[0][1] and CENTRE_IN[1][0] <= where(b)[1] <= CENTRE_IN[1][1]]
        if on:
            x0, y0, x1, y1, sc = max(on, key=lambda b: b[4])[:5]
            if tg.get('marks') is None or tg['aim_src'] == 'model':
                self.lay_line(tg, tr, cam, (x0, y0, x1, y1), focal, cv, 'box')
                res.append('aim')
                return
            w, h = ((x1 - x0) / focal, (y1 - y0) / focal)
            same = any((1 / STEADY_SIZE <= w / max(bw, 1e-09) <= STEADY_SIZE and 1 / STEADY_SIZE <= h / max(bh, 1e-09) <= STEADY_SIZE and (bs >= STEADY_SCORE) for bw, bh, bs in tg['sizes']))
            tg['sizes'] = (tg['sizes'] + [(w, h, float(sc))])[-6:]
            cut = x0 < 3 or y0 < 3 or x1 > 637 or (y1 > high - 3)
            if kind == 'thermal' and tg.get('low') and LOW_SURE > 0.0:
                sure = sc >= LOW_SURE
            elif kind == 'thermal' and tg.get('low'):
                sure = sc >= LOW_T_SCORE or (sc >= STEADY_T_SCORE and same)
            elif kind == 'thermal':
                sure = sc >= REPORT_T_SCORE or (sc >= STEADY_T_SCORE and same)
            else:
                sure = sc >= REPORT_BOX_SCORE or (sc >= STEADY_SCORE and same)
                if tg.get('beast_seen') and (not tg.get('seen_thermal')):
                    sure = False
            if kind == 'thermal' and UNDER_SURE[0] > 0.0 and (not sure) and self.crown_in(tr['xy']) and not (tg.get('low') and LOW_SURE > 0.0):
                sure = sc >= UNDER_SURE[0] or (sc >= UNDER_SURE[1] and same)
            if sure and (not cut) and sc < SURE_WOULD:
                self.counts['floor_would'] += 1
                if sc < SURE_FLOOR:
                    sure = False
            if cut or not sure:
                tg['lowbox'] = tg.get('lowbox', 0) + 1
                res.append('edge-cut' if cut else 'low-box')
                tg['centred'] = None
                return
            res.append('T+' if kind == 'thermal' else 'ok')
            others = [b for b in cands if box_iou(b[:4], (x0, y0, x1, y1)) < 0.2 and b[4] >= ZOOM_SCORE2]
            tg['centred'] = {'t': float(tf), 'box': (x0, y0, x1, y1), 'score': float(sc), 'cam': cam, 'focal': focal, 'kind': kind, 'share': ((x0 + x1) / 2 / 640, (y0 + y1) / 2 / high, (x1 - x0) / 640, (y1 - y0) / high), 'others': others, 'around': [b for b in tg.get('all_now', []) if box_iou(b[:4], (x0, y0, x1, y1)) < 0.2 and b[4] >= ZOOM_SCORE2], 'parts': [tuple((float(v) for v in b[:5])) for b in boxes]}
            return
        x0, y0, x1, y1, sc = min(cands, key=lambda b: math.hypot((b[0] + b[2]) / 2 - 320.0, (b[1] + b[3]) / 2 - cv))[:5]
        self.lay_line(tg, tr, cam, (x0, y0, x1, y1), focal, cv, 'box')
        res.append('aim')

    def lay_line(self, tg, tr, cam, box, focal, cv, src, downs=None):
        x0, y0, x1, y1 = box
        ray = self.pixel_ray(cam, (x0 + x1) / 2, y0 + AIM_DOWN * (y1 - y0), focal=focal, cv=cv)
        q = self.spot_on(cam, ray, tr)
        reach = float(np.clip(np.linalg.norm(q - cam[0]), 6.0, 45.0)) if q is not None else 14.0
        tg['downs'] = tuple(downs) if downs is not None else tuple(MARKS_DOWN)
        tg['marks'] = [cam[0] + reach * self.pixel_ray(cam, (x0 + x1) / 2, y0 + f_ * (y1 - y0), focal=focal, cv=cv) for f_ in tg['downs']]
        tg['mark_i'] = 0
        tg['aim'], tg['aim_src'] = (tg['marks'][0], src)
        tg['aimed_since'], tg['shots'], tg['centred'] = (None, [], None)

    def under_foot(self, c, s1, s2, tr):
        if c['kind'] != 'thermal' or not self.crown_in(tr['xy'], 1.0):
            return None
        cam, focal = (c['cam'], c['focal'])
        x0, y0, x1, y1 = c['box']
        fr = self.pixel_ray(cam, (x0 + x1) / 2, y1 - 0.03 * (y1 - y0), focal=focal, cv=256.0)
        if fr[2] > -0.01:
            return None
        fp = self.on_ground(cam[0], fr)
        if fp is None:
            return None
        e = np.asarray(cam[0], float)
        dfp = float(np.hypot(*(np.asarray(fp[:2], float) - e[:2])))
        why = None
        if float(np.hypot(*(np.asarray(fp[:2], float) - np.asarray(tr['xy'], float)))) > UNDER_FOOT_M[0]:
            why = 'track'
        elif UNDER_FOOT_PX_M > 0.0 and dfp / focal / max(math.sin(math.atan2(float(e[2]) - float(fp[2]), max(dfp, 1e-06))), 1e-03) > UNDER_FOOT_PX_M:
            why = 'flat'
        for s in (s1, s2):
            if why is not None:
                break
            g = self.surveyed(s[:2])
            if g is None:
                why = 'survey'
                break
            hs = float(s[2]) - float(g)
            ds = float(np.hypot(*(np.asarray(s[:2], float) - e[:2])))
            on_body = BODY_LOW_LEAST_M <= hs <= BODY_REACH_M and abs(ds - dfp) <= 0.6
            behind = hs < 0.3 and -0.4 <= ds - dfp <= UNDER_FOOT_M[1]
            if not (on_body or behind):
                why = 'laser'
        if TRACE:
            self.log.append(('foot', round(float(self.hist[-1][0]) if self.hist else 0.0, 1), why, [round(float(v), 2) for v in fp], round(dfp, 2), [round(float(v), 2) for v in s1], [round(float(v), 2) for v in s2], [round(float(v), 1) for v in tr['xy']], [round(float(v)) for v in c['box']]))
        if why is not None:
            return None
        g = self.surveyed(fp[:2])
        return np.array([float(fp[0]), float(fp[1]), (float(g) if g is not None else float(fp[2])) + 0.8])

    def foot_shot(self, c, s1, s2, tr):
        if c['kind'] != 'thermal' or not self.crown_in(tr['xy'], SECOND_TRACK_PAD_M):
            return None
        fp = self.foot_point(c)
        if fp is None:
            return None
        on = [s for s in (s1, s2) if float(np.hypot(*(np.asarray(s[:2], float) - np.asarray(fp[:2], float)))) <= FOOT_SHOT_M]
        if len(on) != 1:
            return None
        g = self.surveyed(on[0][:2])
        if g is None or not BODY_LOW_LEAST_M <= float(on[0][2]) - float(g) <= BODY_REACH_M:
            return None
        xy = 0.5 * (np.asarray(on[0][:2], float) + np.asarray(fp[:2], float))
        return np.array([float(xy[0]), float(xy[1]), float(g) + 0.8])

    def agree_point(self, c, s1, s2, tr, within):
        # The estimate of where the body stands that two of the other three agree with: the second shot, the first,
        # the foot of the box on the ground, the track, tried in that order. None when none has two others that near.
        fp = self.foot_point(c) if c['kind'] == 'thermal' else None
        shots = (np.asarray(s2, float), np.asarray(s1, float))
        flat = [shots[0][:2], shots[1][:2], None if fp is None else np.asarray(fp[:2], float), np.asarray(tr['xy'], float)[:2]]
        best, most = (None, -1)
        for i, p in enumerate(flat):
            if p is None:
                continue
            n = sum((1 for j, q in enumerate(flat) if j != i and q is not None and float(np.hypot(*(p - q))) <= within))
            if n > most:
                best, most = (i, n)
        if best is None or most < AGREE_NEED:
            return None
        if best < 2:
            return shots[best].copy()
        g = self.surveyed(flat[best])
        if g is None:
            return None
        return np.array([float(flat[best][0]), float(flat[best][1]), float(g) + 0.8])

    def foot_err(self, c):
        cam = c['cam']
        x0, y0, x1, y1 = c['box']
        fr = self.pixel_ray(cam, (x0 + x1) / 2, y1 - 0.03 * (y1 - y0), focal=c['focal'], cv=256.0)
        if fr[2] > -0.01:
            return (None, 99.0)
        fp = self.on_ground(cam[0], fr)
        if fp is None:
            return (None, 99.0)
        e = np.asarray(cam[0], float)
        dfp = float(np.hypot(*(np.asarray(fp[:2], float) - e[:2])))
        return (fp, dfp / c['focal'] / max(math.sin(math.atan2(float(e[2]) - float(fp[2]), max(dfp, 1e-06))), 1e-03))

    def foot_agree(self, c, body, tr):
        if not UNDER_FOOT & 4:
            return True
        fp, px = self.foot_err(c)
        ok = fp is not None and (UNDER_FOOT_PX_M <= 0.0 or px <= UNDER_FOOT_PX_M) and float(np.hypot(*(np.asarray(fp[:2], float) - np.asarray(body[:2], float)))) <= 1.0
        if TRACE:
            self.log.append(('foot-agree', round(float(c['t']), 1), bool(ok), None if fp is None else [round(float(v), 2) for v in fp], round(float(px), 3), [round(float(v), 2) for v in body]))
        return ok

    def part_foot(self, c, body, tg):
        # A box too small for a body, at a low look: does its foot stand on the point named? Counts where 0.5 m
        # would let the try go on; lets it go on only with TF2_PART_FOOT_M set. It reads and changes nothing else.
        try:
            if not tg.get('low'):
                return False
            fp = self.foot_point(c)
            if fp is None:
                return False
            look = np.asarray(body, float)[:2] - c['cam'][0][:2]
            spot = np.asarray(body, float)[:2] + 0.15 * look / max(float(np.hypot(*look)), 1e-06)
            off = float(np.hypot(*(np.asarray(fp[:2], float) - spot)))
        except Exception:
            return False
        if off <= PART_FOOT_WOULD_M:
            self.counts['partfoot_would'] += 1
        return PART_FOOT_M > 0.0 and off <= PART_FOOT_M

    def foot_point(self, c):
        cam, focal = (c['cam'], c['focal'])
        x0, y0, x1, y1 = c['box']
        fr = self.pixel_ray(cam, (x0 + x1) / 2, y1 - 0.03 * (y1 - y0), focal=focal, cv=256.0)
        if fr[2] > -0.01:
            return None
        return self.on_ground(cam[0], fr)

    def union_share(self, c, body, tr):
        if c['kind'] != 'thermal' or not self.crown_in(tr['xy'], 1.0):
            return c['share']
        x0, y0, x1, y1 = c['box']
        u = [x0, y0, x1, y1]
        rng = float(np.linalg.norm(np.asarray(body, float) - c['cam'][0]))
        for b in c.get('parts') or []:
            if max(abs(b[0] - x0), abs(b[1] - y0), abs(b[2] - x1), abs(b[3] - y1)) < 0.5:
                continue
            ov = min(b[2], x1) - max(b[0], x0)
            if ov < 0.5 * min(b[2] - b[0], x1 - x0):
                continue
            gap = max(b[1], y0) - min(b[3], y1)
            if gap > 0.35 * max(b[3] - b[1], y1 - y0):
                continue
            n = [min(u[0], b[0]), min(u[1], b[1]), max(u[2], b[2]), max(u[3], b[3])]
            if (n[3] - n[1]) * rng / c['focal'] > 2.1 or (n[2] - n[0]) * rng / c['focal'] > 1.6:
                continue
            u = n
        if max(abs(u[0] - x0), abs(u[1] - y0), abs(u[2] - x1), abs(u[3] - y1)) < 0.5:
            return c['share']
        self.log.append(('union', round(float(c['t']), 1), [round(float(v)) for v in c['box']], [round(float(v)) for v in u]))
        return ((u[0] + u[2]) / 2 / 640, (u[1] + u[3]) / 2 / 512.0, (u[2] - u[0]) / 640, (u[3] - u[1]) / 512.0)

    def drop_note(self, kind, box, score, why):
        # A development trace, off unless TF2_CANDS is set: a detector box that did not become (or feed) a track, and
        # the rule that set it aside, so a debug runner can ask the judge who stood in it. Changes nothing.
        if CAND_LOG and len(self.drops) < 4000:
            self.drops.append((kind, [int(round(float(v))) for v in box[:4]], round(float(score), 3), why))

    def cand_note(self, c, tr, res, n0, body=None, s1=None, s2=None):
        # A development trace, off unless TF2_CANDS is set: what the pilot would have reported at this moment (the
        # box it would send, the point it would name) and the other points it could have named, so a debug runner
        # can ask the judge what each was worth. It reads nothing the flight does not already hold, changes nothing.
        if not CAND_LOG or len(self.cands) >= 800:
            return

        def r2(v):
            return None if v is None else [round(float(x_), 2) for x_ in np.asarray(v, float).flatten()[:3]]
        spot = None
        if body is not None:
            look = np.asarray(body, float)[:2] - c['cam'][0][:2]
            spot = np.asarray(body, float)[:2] + 0.15 * look / max(float(np.hypot(*look)), 1e-06)
        try:
            fp = self.foot_point(c) if c['kind'] == 'thermal' else None
        except Exception:
            fp = None
        self.cands.append({'ft': round(float(c['t']), 2), 'kind': c['kind'], 'share': [round(float(v), 4) for v in c['share']], 'score': round(float(c['score']), 3), 'spot': r2(spot), 'body': r2(body), 's1': r2(s1), 's2': r2(s2), 'trk': r2(tr['xy']), 'foot': r2(fp), 'eye': r2(c['cam'][0]), 'id': tr.get('id'), 'low': bool(self.target.get('low')) if self.target else None, 'res': res, 'n0': int(n0)})

    def pose_differs(self, o, c, body, spot):
        if not HOLD_POSE or o.get('rep_hm') is None:
            return False
        bx0, by0, bx1, by1 = c['box']
        rng = float(np.linalg.norm(np.asarray(body, float) - c['cam'][0]))
        hm, asp = ((by1 - by0) * rng / float(c['focal']), (by1 - by0) / max(bx1 - bx0, 1.0))
        squat = hm < HOLD_POSE_M[0] and asp < HOLD_POSE_M[1]
        o_squat = o['rep_hm'] < HOLD_POSE_M[0] and o['rep_asp'] < HOLD_POSE_M[1]
        o_tall = o['rep_hm'] >= HOLD_POSE_M[2] and o['rep_asp'] >= HOLD_POSE_M[3]
        why = None
        if HOLD_POSE & 1 and squat and o_tall:
            why = 'squat-vs-tall'
        elif HOLD_POSE & 2 and o_squat and float(np.hypot(*(np.asarray(o['pin'], float) - np.asarray(spot, float)))) >= HOLD_POSE_M[4]:
            why = 'crouched-reported'
        if why is not None:
            self.log.append(('pose-free', round(float(c['t']), 1), o['id'], why, round(hm, 2), round(asp, 2), round(float(o['rep_hm']), 2), round(float(o['rep_asp']), 2)))
            return True
        return False

    def try_report2(self, tg, tr, t):
        c = tg['centred']
        if c['kind'] == 'thermal' and (not THERMAL_REPORT):
            tg['centred'] = None
            return
        if c['kind'] == 'thermal' and self.feed_t is not None and (abs(float(self.feed_t) - c['t']) > 1e-06):
            tg['centred'] = None
            return
        if c['kind'] == 'thermal':
            before = [s_ for s_ in tg['shots'] if s_[0] <= c['t'] - 0.6]
            after = [s_ for s_ in tg['shots'] if abs(s_[0] - c['t']) <= 0.13]
            if not after or not before:
                return
        else:
            before = [s_ for s_ in tg['shots'] if s_[0] <= c['t'] + 0.02]
            after = [s_ for s_ in tg['shots'] if s_[0] >= c['t'] + 0.15]
        if TRACE:
            self.log.append(('try', c['kind'], round(float(t), 2), round(c['t'], 2), [round(s_[0], 2) for s_ in tg['shots']], len(before), len(after)))
        if not after:
            if t - c['t'] > 1.8:
                tg['centred'] = None
            return
        if not before:
            tg['centred'] = None
            return
        s1, s2 = (before[-1][1], after[0][1])
        res = tg.setdefault('zres', [])
        n_res = len(res)
        m1, m2 = (before[-1][2], after[0][2])
        hi, lo = (s1, s2) if m1 < m2 else (s2, s1)
        across, rise = (float(np.hypot(*s1[:2] - s2[:2])), float(hi[2] - lo[2]))
        near = across <= LASER_PAIR_M and rise >= LASER_RISE_M
        steep = LASER_PAIR_M < across <= LASER_ACROSS_M and rise >= max(LASER_RISE_M, LASER_STEEP * across)
        tall, h1, h2 = (False, None, None)
        if LASER_BY_HEIGHT and m1 != m2:
            g1, g2 = (self.surveyed(s1[:2]), self.surveyed(s2[:2]))
            if g1 is not None:
                h1, h2 = (float(s1[2]) - float(g1), float(s2[2]) - float(g2))
                tall = not (near or steep) and across <= LASER_ACROSS_M and (min(h1, h2) >= BODY_LOW_LEAST_M) and (max(h1, h2) <= BODY_REACH_M)
                if tall and across > TALL_WOULD_M:
                    self.counts['tallfar_would'] += 1
                    if across > TALL_ACROSS_M:
                        tall = False
                if tall and TALL_GUARD > 0.0 and across > TALL_GUARD and self.crown_in(tr['xy'], 1.0):
                    tall = False
                    self.log.append(('tall-guard', round(float(t), 1), round(across, 2)))
        foot_b = self.under_foot(c, s1, s2, tr) if (UNDER_FOOT & 1 and (m1 == m2 or not (near or steep or tall))) else None
        if foot_b is None and (m1 == m2 or not (near or steep or tall)):
            fs_ = self.foot_shot(c, s1, s2, tr)
            if fs_ is not None:
                self.counts['foot_would'] += 1
                if FOOT_SHOT:
                    foot_b = fs_
        if foot_b is None and COMP_FOOT > 0.0 and tr.get('comp_xy') is not None and (m1 == m2 or not (near or steep or tall)) and (not self.crown_in(tr['xy'], 1.0)):
            fp_c = self.foot_point(c)
            if fp_c is not None and float(np.hypot(*(np.asarray(fp_c[:2], float) - np.asarray(tr['comp_xy'], float)))) <= COMP_FOOT:
                g_c = self.surveyed(fp_c[:2])
                foot_b = np.array([float(fp_c[0]), float(fp_c[1]), (float(g_c) if g_c is not None else float(fp_c[2])) + 0.8])
                res.append('comp-foot')
                self.log.append(('comp-foot', round(float(t), 1), tr['id'], [round(float(v), 2) for v in fp_c[:2]], [round(float(v), 2) for v in tr['comp_xy']]))
        if foot_b is None and (m1 == m2 or not (near or steep or tall)):
            tr['laser_n'] = tr.get('laser_n', 0) + 1
            ag_ = self.agree_point(c, s1, s2, tr, AGREE_M if AGREE_M > 0.0 else AGREE_WOULD_M) if tr['laser_n'] >= AGREE_AFTER else None
            if ag_ is not None:
                self.counts['agree_would'] += 1
                if AGREE_M > 0.0:
                    foot_b = ag_
                    res.append('agree')
        if foot_b is not None:
            res.append('foot')
        if foot_b is None and (m1 == m2 or not (near or steep or tall)):
            res.append('laser-apart' if across > LASER_PAIR_M else 'laser-flat')
            self.cand_note(c, tr, res, n_res, s1=s1, s2=s2)
            if TRACE:
                self.log.append(('pair-fail', round(float(t), 1), c['kind'], int(m1), int(m2), [round(float(v), 2) for v in s1], [round(float(v), 2) for v in s2], [round(float(v), 2) for v in c['cam'][0]], [round(float(v)) for v in c['box']], bool(tg.get('low')), bool(tg.get('far')), [round(float(v), 1) for v in tr['xy']]))
            tg['centred'] = None
            tg['laser_fails'] = tg.get('laser_fails', 0) + 1
            if tg['laser_fails'] >= LASER_TRIES:
                tg['no_flat'] = True
            elif LASER_BY_HEIGHT and m1 != m2:
                downs = MARK_SETS[tg['laser_fails'] % len(MARK_SETS)]
                if h1 is not None:
                    ok1, ok2 = (BODY_LOW_LEAST_M <= h1 <= BODY_REACH_M, BODY_LOW_LEAST_M <= h2 <= BODY_REACH_M)
                    if ok1 != ok2:
                        was = tg.get('downs') or tuple(MARKS_DOWN)
                        keep, gone = (float(was[int(m1 if ok1 else m2)]), float(was[int(m2 if ok1 else m1)]))
                        other = next((f_ for f_ in (0.45, 0.3, 0.6, 0.75) if abs(f_ - keep) > 0.05 and abs(f_ - gone) > 0.05))
                        downs = tuple(sorted((keep, other)))
                self.lay_line(tg, tr, c['cam'], c['box'], c['focal'], 256.0 if c['kind'] == 'thermal' else 240.0, 'box', downs=downs)
            return
        body = 0.5 * (s1 + s2) if near or (tall and across <= 0.6) else np.asarray(s2, float).copy() if tall else np.asarray(hi, float).copy()
        if tall and across > TALL_WOULD_M and c['kind'] == 'thermal':
            fp_t = self.foot_point(c)
            if fp_t is not None and float(np.hypot(*(np.asarray(s1[:2], float) - np.asarray(fp_t[:2], float)))) < float(np.hypot(*(np.asarray(s2[:2], float) - np.asarray(fp_t[:2], float)))):
                self.counts['tallpick_would'] += 1
                if TALL_PICK_M > 0.0 and across > TALL_PICK_M:
                    body = np.asarray(s1, float).copy()
                    res.append('tall-pick')
        if foot_b is not None:
            body = foot_b
        if foot_b is None and UNDER_FRONT_M > 0.0 and c['kind'] == 'thermal' and self.crown_in(tr['xy'], 1.0):
            fp_f = self.foot_point(c)
            if fp_f is not None and float(np.hypot(*(np.asarray(fp_f[:2], float) - np.asarray(tr['xy'], float)))) <= UNDER_FOOT_M[0]:
                d_l = float(np.hypot(*(np.asarray(body[:2], float) - c['cam'][0][:2])))
                d_f = float(np.hypot(*(np.asarray(fp_f[:2], float) - c['cam'][0][:2])))
                if d_f - d_l > UNDER_FRONT_M:
                    res.append('foot-front')
                    g_f = self.surveyed(fp_f[:2])
                    body = np.array([float(fp_f[0]), float(fp_f[1]), (float(g_f) if g_f is not None else float(fp_f[2])) + 0.8])
        self.cand_note(c, tr, res, n_res, body=body, s1=s1, s2=s2)
        g_hi, g_lo = (self.surveyed(hi[:2]), self.surveyed(lo[:2]))
        if tall:
            res.append('tall')
        elif foot_b is None and g_hi is not None and (float(lo[2]) - float(g_lo) > BODY_LOW_MOST_M or not BODY_HIGH_LEAST_M <= float(hi[2]) - float(g_hi) <= BODY_HIGH_MOST_M):
            self.counts['height_would'] += 1
            if HEIGHT_GATE:
                res.append('height')
                tg['centred'] = None
                tg['laser_fails'] = tg.get('laser_fails', 0) + 1
                if tg['laser_fails'] >= LASER_TRIES:
                    tg['no_flat'] = True
                return
            res.append('height-off')
        if TRUNK_RULE and 0 < len(self.maps.crowns) < 64:
            cr_ = np.asarray(self.maps.crowns, float)
            from_trunk = np.hypot(cr_[:, 0] - float(body[0]), cr_[:, 1] - float(body[1]))
            if bool(np.any(from_trunk < np.minimum(1.2, 0.4 * cr_[:, 2]) - TRUNK_SLACK_M)):
                res.append('trunk')
                tg['centred'] = None
                tg['laser_fails'] = tg.get('laser_fails', 0) + 1
                if tg['laser_fails'] >= LASER_TRIES:
                    tg['no_flat'] = True
                return
        if steep:
            res.append('steep')
        if float(np.linalg.norm(body - c['cam'][0])) > FAR_REPORT_M:
            res.append('too-far')
            tg['centred'], tg['no_flat'] = (None, True)
            return
        cam, focal, kind = (c['cam'], c['focal'], c['kind'])
        cv = 256.0 if kind == 'thermal' else 240.0
        x0, y0, x1, y1 = c['box']
        if kind == 'thermal' and max(x1 - x0, y1 - y0) * float(np.linalg.norm(body - cam[0])) / focal < (UNDER_FOOT_M[2] if UNDER_FOOT & 2 and self.crown_in(tr['xy'], 1.0) and self.foot_agree(c, body, tr) else T_BODY_MIN_M):
            if self.part_foot(c, body, tg):
                res.append('part-foot')
            else:
                res.append('part-box')
                tg['centred'] = None
                return
        look = body[:2] - cam[0][:2]
        look = look / max(float(np.hypot(*look)), 1e-06)
        spot = body[:2] + 0.15 * look
        cell = self.maps.cell(spot)
        if not (self.maps.inside[cell] and self.maps.edge_d[cell] >= FIELD_IN_M) or float(np.hypot(*spot)) < DOCK_KEEP_M - 1.0:
            res.append('off-field')
            tg['centred'], tg['no_flat'] = (None, True)
            tr['dead'] = True
            return
        if LASER_FOOT_M > 0.0:
            fray_ = self.pixel_ray(cam, *self.foot(x0, y0, x1, y1), focal=focal, cv=cv)
            fp_ = self.on_ground(cam[0], fray_) if fray_[2] < -0.001 else None
            if fp_ is not None and float(np.hypot(*(body[:2] - cam[0][:2]))) - float(np.hypot(*(np.asarray(fp_[:2], float) - cam[0][:2]))) > LASER_FOOT_M:
                res.append('laser-behind')
                tg['centred'] = None
                return
        if LASER_BOX_MARGIN >= 0.0:
            uv_chk = self.project(cam, body, focal=focal, cv=cv)
            bw_chk = max(x1 - x0, 1.0)
            if uv_chk is not None and not (x0 - LASER_BOX_MARGIN * bw_chk <= uv_chk[0] <= x1 + LASER_BOX_MARGIN * bw_chk):
                res.append('laser-off-box')
                tg['centred'] = None
                return
        tr['fix'], tr['fix_g'] = (np.asarray(spot, float), float(body[2]) - 0.6)
        if TRACE:
            self.log.append(('pair-ok', round(float(t), 1), c['kind'], int(m1), int(m2), [round(float(v), 2) for v in s1], [round(float(v), 2) for v in s2], [round(float(v), 2) for v in c['cam'][0]], [round(float(v)) for v in c['box']], bool(tg.get('low')), bool(tg.get('far')), [round(float(v), 1) for v in tr['xy']]))
        self.place(tr)
        known = [o for o in self.tracks if o is not tr and o['reported'] and (o.get('pin_body') is not None)]
        here = np.asarray(self.hist[-1][1][:2], float) if self.hist else np.asarray(cam[0][:2], float)
        held_still = bool(STILL_RULE and float(np.hypot(*here - body[:2])) <= STOP_NEAR_M)
        uvb = self.project(cam, body, focal=focal, cv=cv)
        fy_now = None if uvb is None else float(np.clip((uvb[1] - y0) / max(y1 - y0, 1e-06), 0.0, 1.0))
        at_now = (float(before[-1][0]), float(after[0][0]), float(c['t']))
        steep_look = not tg.get('low') and float(cam[0][2]) - float(body[2]) >= 0.45 * float(np.hypot(*cam[0][:2] - body[:2]))
        comps = []
        if c.get('around') and steep_look:
            for bx0, by0, bx1, by1 in [b[:4] for b in c['around']]:
                ray_ = self.pixel_ray(cam, (bx0 + bx1) / 2, (by0 + by1) / 2, focal=focal, cv=cv)
                if ray_[2] > -0.001:
                    continue
                k_ = (float(body[2]) - float(cam[0][2])) / float(ray_[2])
                if not 0.0 < k_ < 150.0:
                    continue
                q_ = (cam[0] + k_ * ray_)[:2]
                d_ = float(np.hypot(*q_ - spot))
                if 0.6 <= d_ <= GROUP_REACH_M and all((float(np.hypot(*q_ - q2)) >= 0.6 and box_iou((bx0, by0, bx1, by1), b2) < 0.2 for _d2, q2, b2 in comps)):
                    comps.append((d_, np.asarray(q_, float), (bx0, by0, bx1, by1)))
        pair_mate, pair_w = (None, None)
        if PAIR_RULE:
            suspects = [o for o in known if o.get('pair_v') is not None and (not o.get('still')) and (not o.get('rooted')) and (float(np.hypot(*np.asarray(o['pin'], float) - spot)) <= (WPAIR_M[1] if WPAIR & 4 else PAIR_ZONE_M)) and (not (o.get('pair_hyp') and self.near_home(o, spot, c['t'])))]
            one = [q_ for q_ in comps if q_[0] < PAIR_WALK_M]
            for o in suspects:
                if len(comps) == 1 and len(one) == 1:
                    w_ = np.asarray(one[0][1], float) - np.asarray(spot, float)
                    v_ = np.asarray(o['pair_v'], float)
                    cos_ = float(w_ @ v_) / max(float(np.hypot(*w_)) * float(np.hypot(*v_)), 1e-06)
                    if TRACE:
                        self.log.append(('pair', round(float(t), 1), o['id'], round(cos_, 2), [round(float(x_), 2) for x_ in w_], [round(float(x_), 2) for x_ in v_], round(float(np.hypot(*np.asarray(o['pin'], float) - spot)), 2)))
                    if WPAIR & 16 and cos_ >= PAIR_COS and o.get('pair_hyp'):
                        res.append('pair-front')
                        q_c = np.asarray(one[0][1], float)
                        o['pin'] = np.asarray(spot, float).copy()
                        o['xy'] = np.asarray(spot, float).copy()
                        o['pin_body'] = np.asarray(body, float).copy()
                        o['pin_fy'] = fy_now
                        o['pin_side'] = math.atan2(float(cam[0][1] - spot[1]), float(cam[0][0] - spot[0]))
                        o['still'], o['calm_t'] = (bool(held_still), None)
                        o['pair_v'], o['pair_hyp'] = (w_.copy(), False)
                        self.at_home(o, c['t'])
                        tg['centred'] = None
                        tr['reported'], tr['dup'] = (True, True)
                        self.tracks = [x for x in self.tracks if x is not tr]
                        tr2 = min((x for x in self.tracks if (not x['reported']) and (not x.get('dead')) and (float(np.hypot(*x['xy'] - q_c)) <= 1.2)), key=lambda x: float(np.hypot(*x['xy'] - q_c)), default=None)
                        if tr2 is None:
                            tr2 = self.track_of(q_c, new=True)
                        tr2['fix'], tr2['fix_g'] = (q_c.copy(), float(body[2]) - 0.6)
                        tr2['xy'] = q_c.copy()
                        tr2['warm'], tr2['weak'], tr2['blank'] = (True, False, False)
                        tr2.pop('held', None)
                        tr2['n'] = max(tr2['n'], 3)
                        tr2['best'] = max(tr2.get('best', 0.0), 0.6)
                        tr2['companion_of'], tr2['comp_t'] = (o['id'], float(t))
                        self.apart.add(frozenset((o['id'], tr2['id'])))
                        self.companion_next = (tr2, float(t))
                        self.log.append(('pair-front', round(float(t), 1), o['id'], tr2['id'], [round(float(v), 2) for v in q_c]))
                        self.sync_people()
                        return
                    if cos_ >= PAIR_COS and (not (WPAIR and o.get('pair_hyp'))):
                        res.append('pair-same')
                        o['pin'] = np.asarray(spot, float).copy()
                        o['xy'] = np.asarray(spot, float).copy()
                        o['pin_body'] = np.asarray(body, float).copy()
                        o['pin_fy'] = fy_now
                        o['pin_side'] = math.atan2(float(cam[0][1] - spot[1]), float(cam[0][0] - spot[0]))
                        o['still'], o['calm_t'] = (bool(held_still), None)
                        o['pair_v'] = w_.copy()
                        self.at_home(o, c['t'])
                        tg['centred'] = None
                        tr['reported'], tr['dup'] = (True, True)
                        self.tracks = [x for x in self.tracks if x is not tr]
                        self.sync_people()
                        return
                    if cos_ <= -PAIR_COS and (not (WPAIR_GUARD & 1 and any((x_ is not o and x_['reported'] and x_.get('pin') is not None and float(np.hypot(*(np.asarray(x_['pin'], float) - np.asarray(one[0][1], float)))) <= 1.2 for x_ in self.tracks)))) and (not (WPAIR_GUARD & 2 and o.get('pair_hyp') and float(np.hypot(*(np.asarray(o['pin'], float) - np.asarray(spot, float)))) > WPAIR_HYP_M)):
                        o2 = next((x for x in known if x['id'] == o.get('pair_with')), None)
                        if o2 is not None and (not o2.get('still')) and (not o2.get('rooted')):
                            res.append('pair-same')
                            o2['pin'] = np.asarray(spot, float).copy()
                            o2['xy'] = np.asarray(spot, float).copy()
                            o2['pin_body'] = np.asarray(body, float).copy()
                            o2['pin_fy'] = fy_now
                            o2['pin_side'] = math.atan2(float(cam[0][1] - spot[1]), float(cam[0][0] - spot[0]))
                            o2['still'], o2['calm_t'] = (bool(held_still), None)
                            o2['pair_v'] = w_.copy()
                            self.at_home(o2, c['t'])
                            tg['centred'] = None
                            tr['reported'], tr['dup'] = (True, True)
                            self.tracks = [x for x in self.tracks if x is not tr]
                            self.sync_people()
                            return
                        if o2 is None:
                            pair_mate, pair_w = (o, w_)
                            if WPAIR:
                                res.append('pair-mate')
                        break
        for o in known:
            if o is pair_mate:
                continue
            d3 = float(np.linalg.norm(np.asarray(o['pin_body'], float) - body))
            inside = self.box_holds(cam, (x0, y0, x1, y1), o['pin_body'], focal=focal, cv=cv)
            if d3 < 0.35 or (inside and d3 < SAME_BODY_M) or (self.is_still(o) and float(np.hypot(*np.asarray(o['pin'], float) - spot)) < STILL_SAME_M):
                res.append('same-body')
                self.at_home(o, c['t'])
                if held_still and STILL_RULE and (not o.get('rooted')):
                    o['still'], o['calm_t'] = (True, None)
                tg['centred'] = None
                tr['reported'], tr['dup'] = (True, True)
                self.tracks = [x for x in self.tracks if x is not tr]
                self.sync_people()
                return
        under_x = self.crown_in(spot, CR_PAD_M)
        if under_x:
            twin = next((o for o in known if float(np.hypot(*o['pin'] - spot)) < UNDER_SAME_M), None)
            if twin is not None:
                res.append('same-body')
                self.at_home(twin, c['t'])
                tg['centred'] = None
                tr['reported'], tr['dup'] = (True, True)
                self.tracks = [x for x in self.tracks if x is not tr]
                self.sync_people()
                return
        if STILL_RULE:
            uvs = [(o, self.project(cam, o['pin_body'], focal=focal, cv=cv)) for o in known if self.is_still(o) and float(np.hypot(*np.asarray(o['pin'], float) - spot)) < GROUP_M]
            r_body = float(np.linalg.norm(np.asarray(body, float) - cam[0]))
            if any((uv is not None and x0 <= uv[0] <= x1 and (y0 <= uv[1] <= y1) and (float(np.linalg.norm(np.asarray(o_['pin_body'], float) - cam[0])) < r_body - 0.2) for o_, uv in uvs)):
                res.append('two-in-box')
                tg['centred'] = None
                tg['laser_fails'] = tg.get('laser_fails', 0) + 1
                if tg['laser_fails'] >= LASER_TRIES:
                    tg['no_flat'] = True
                return
        if tg.get('from') is not None and (not under_x) and (not tr.get('noview')) and (not tr.get('far_ok')) and (not tr.get('near_failed')):
            self.counts['fromfix_would'] += 1
            if FROM_FIX_GATE:
                res.append('from-fix')
                tr['from_fix'] = True
                tg['centred'], tg['no_flat'] = (None, True)
                return
            res.append('from-fix-off')
        since = float(before[-1][0]) - 0.05 if held_still else None
        if since is not None:
            s0, b0 = (tg.get('still_since0'), tg.get('still_body0'))
            if s0 is not None and b0 is not None and (float(np.hypot(*np.asarray(b0, float)[:2] - np.asarray(body, float)[:2])) < STILL_SAME_M):
                since = min(since, float(s0))
            else:
                tg['still_since0'], tg['still_body0'] = (float(since), np.asarray(body, float).copy())
        grouped = not under_x and any((o.get('group') and STILL_SAME_M <= float(np.hypot(*np.asarray(o['pin'], float) - spot)) <= STATIC_NEAR_M for o in known))
        if grouped:
            res.append('group-man')
        need = [] if under_x or grouped else sorted((o for o in known if float(np.hypot(*o['pin'] - spot)) < WALK_ZONE_M and (not self.crown_in(o['pin'])) and (o is not pair_mate) and (not self.pose_differs(o, c, body, spot)) and (not (WPAIR & 8 and tr.get('companion_of') == o['id'] and c['t'] - float(tr.get('comp_t', -1e9)) <= COMPANION_S)) and (not self.is_still(o)) and (not self.apart_seen(o, body, since=since, at=at_now, fyb=fy_now, now=at_now[0])) and (not self.near_home(o, spot, c['t']))), key=lambda o: float(np.hypot(*o['pin'] - spot)))
        group_now = False
        if need and c.get('around') and steep_look:
            near_him = []
            for bx0, by0, bx1, by1 in [b[:4] for b in c['around']]:
                ray_ = self.pixel_ray(cam, (bx0 + bx1) / 2, (by0 + by1) / 2, focal=focal, cv=cv)
                if ray_[2] > -0.001:
                    continue
                k_ = (float(body[2]) - float(cam[0][2])) / float(ray_[2])
                d_ = float(np.hypot(*(cam[0] + k_ * ray_)[:2] - spot)) if 0.0 < k_ < 150.0 else 99.0
                if 0.6 <= d_ <= GROUP_REACH_M:
                    near_him.append(d_)
            far_two = any((abs(ba[0] + ba[2] - (bb[0] + bb[2])) / 2.0 >= 0.6 * max(ba[2] - ba[0], bb[2] - bb[0]) for _da, _qa, ba in comps for _db, _qb, bb in comps))
            if len(near_him) >= 2 and far_two:
                kept = [o for o in need if float(np.hypot(*o['pin'] - spot)) < GROUP_M]
                if len(kept) < len(need):
                    res.append('group')
                need = kept
        if need:
            tg['centred'] = None
            if TRACE:
                self.log.append(('need', round(c['t'], 2), [(o['id'], round(float(np.hypot(*o['pin'] - spot)), 1), round(c['t'] - float(o.get('home_t', -1000000000.0)), 2)) for o in need]))
            if tg.get('checked', 0) >= 2:
                self.counts['heldrep_would'] += 1
                if not HELD_REPORT:
                    res.append('held')
                    tg['no_flat'] = True
                    tr['held'] = tr.get('held', 0) + 1
                    tr['held_t'] = float(self.hist[-1][0]) if self.hist else 0.0
                    return
                res.append('held-off')
            else:
                res.append('home?')
                tg['checked'] = tg.get('checked', 0) + 1
                tg['homecheck'] = {'todo': need, 'who': None, 'since': None, 'aimed': None, 'spot': np.asarray(spot, float), 'body': np.asarray(body, float), 'still_since': since, 'at': at_now, 'fyb': fy_now}
                return
        res.append('report')
        tg['centred'] = None
        if TRACE and c['kind'] == 'thermal' and self.crown_in(tr['xy'], 1.0):
            fp_s, px_s = self.foot_err(c)
            self.log.append(('shot-foot', round(float(t), 1), None if fp_s is None else [round(float(v), 2) for v in fp_s], round(float(px_s), 3), [round(float(v), 2) for v in body], [round(float(v), 2) for v in c['cam'][0]], bool(tg.get('low'))))
        self.log.append(('shot', round(float(t), 1), kind, [round(float(v), 2) for v in s1], [round(float(v), 2) for v in s2], m1, m2, round(float(np.linalg.norm(body - cam[0])), 1), [round(float(v)) for v in c['box']], round(float(c['score']), 2), [round(float(v), 2) for v in spot]))
        how = ('T' if kind == 'thermal' else 'Z') + 'L2'
        bx0_, by0_, bx1_, by1_ = c['box']
        rng_ = float(np.linalg.norm(np.asarray(body, float) - c['cam'][0]))
        tr['rep_hm'], tr['rep_asp'] = ((by1_ - by0_) * rng_ / float(c['focal']), (by1_ - by0_) / max(bx1_ - bx0_, 1.0))
        self.finish_report(tr, spot, self.union_share(c, body, tr) if UNDER_BOX & 1 else c['share'], how, cam, image_kind='feed' if kind == 'thermal' else 'zoom', body=body)
        if LOC_HEAD and kind == 'thermal' and self.pending is not None:
            try:
                self.loc_correct(t, c, tr, tg, s1, s2, m1, m2, across, rise, near, steep, tall, h1, h2, body, spot)
            except Exception as e_:
                self.loc_log.append({'t': round(float(t), 2), 'error': repr(e_)[:200]})
        tr['pin_fy'] = fy_now
        if COMPANION_RULE and tr['reported'] and (not tr.get('dup')):
            self.note_companion(tr, c, body, spot, t)
        if PAIR_RULE and pair_mate is not None:
            q_c = np.asarray(one[0][1], float)
            pair_mate['pin'] = q_c.copy()
            pair_mate['xy'] = q_c.copy()
            pair_mate['pin_body'] = np.array([float(q_c[0]), float(q_c[1]), float(body[2])])
            pair_mate['still'], pair_mate['calm_t'] = (bool(held_still), None)
            pair_mate['pair_v'] = -np.asarray(pair_w, float)
            tr['pair_v'] = np.asarray(pair_w, float).copy()
            pair_mate['pair_with'], tr['pair_with'] = (tr['id'], pair_mate['id'])
            self.at_home(pair_mate, c['t'])
        elif PAIR_RULE and len([o for o in known if o.get('still') and (not o.get('rooted')) and (o.get('pair_with') is None) and (0.6 <= float(np.hypot(*np.asarray(o['pin'], float) - spot)) <= PAIR_WALK_M)]) == 1:
            first = next((o for o in known if o.get('still') and (not o.get('rooted')) and (o.get('pair_with') is None) and (0.6 <= float(np.hypot(*np.asarray(o['pin'], float) - spot)) <= PAIR_WALK_M)))
            tr['pair_v'] = np.asarray(first['pin'], float) - np.asarray(spot, float)
            first['pair_v'] = -np.asarray(tr['pair_v'], float)
            first['pair_with'], tr['pair_with'] = (tr['id'], first['id'])
        elif PAIR_RULE and len(comps) == 1 and (comps[0][0] < PAIR_WALK_M):
            tr['pair_v'] = np.asarray(comps[0][1], float) - np.asarray(spot, float)
            first = next((o for o in known if o.get('pair_with') is None and (not o.get('rooted')) and (float(np.hypot(*np.asarray(o['pin'], float) - np.asarray(comps[0][1], float))) <= 0.7)), None)
            if first is not None:
                first['pair_with'], tr['pair_with'] = (tr['id'], first['id'])
                if first.get('pair_v') is None:
                    first['pair_v'] = -np.asarray(tr['pair_v'], float)
        mates = [o for o in known if o.get('still') and (not self.crown_in(o['pin'])) and (STATIC_PAIR_M <= float(np.hypot(*np.asarray(o['pin'], float) - spot)) <= STATIC_NEAR_M)]
        if group_now:
            mates += [o for o in known if not any((o is m_ for m_ in mates)) and (not self.crown_in(o['pin'])) and any((float(np.hypot(*np.asarray(o['pin'], float) - q_)) <= 0.9 for _d, q_, _b in comps))]
        if (mates or group_now or grouped) and (not self.crown_in(spot)):
            tr['rooted'], tr['group'] = (True, True)
            for o in mates:
                o['rooted'], o['group'] = (True, True)
            if TRACE:
                self.log.append(('group', round(float(t), 1), tr['id'], [o['id'] for o in mates], [round(d_, 2) for d_, _q, _b in comps], bool(grouped)))
        for bx0, by0, bx1, by1, bs in [b[:5] for b in c['others']]:
            ray = self.pixel_ray(cam, (bx0 + bx1) / 2, (by0 + by1) / 2, focal=focal, cv=cv)
            if ray[2] > -0.001:
                continue
            k = (float(body[2]) - float(cam[0][2])) / float(ray[2])
            q = cam[0] + k * ray
            if not 0.0 < k < 150.0 or float(np.hypot(*q[:2] - spot)) > GROUP_M + 1.5 or (not self.maps.plausible(q[:2])):
                continue
            mate = next((o for o in self.tracks if not o['reported'] and o.get('fix') is not None and (float(np.hypot(*o['fix'] - q[:2])) < 0.6)), None)
            if mate is None:
                mate = self.track_of(q[:2], new=True)
                mate['n'], mate['best'] = (3, float(bs))
            mate['fix'], mate['fix_g'], mate['zoomed'], mate['weak'] = (np.asarray(q[:2], float).copy(), float(body[2]) - 0.6, True, False)
            mate['xy'] = mate['fix'].copy()
            self.apart.add(frozenset((tr['id'], mate['id'])))
            self.log.append(('mate', round(float(q[0]), 1), round(float(q[1]), 1), round(float(bs), 2)))
        self.sync_people()

    def steady(self, tg, zxy, zs, w, h, torn=False):
        if zs >= REPORT_BOX_SCORE:
            return True
        if zs < STEADY_SCORE or torn:
            return False
        return any((np.hypot(*q - zxy) < LOOKS_AGREE_M and s >= STEADY_SCORE and (1 / STEADY_SIZE <= w / max(bw, 1e-06) <= STEADY_SIZE) and (1 / STEADY_SIZE <= h / max(bh, 1e-06) <= STEADY_SIZE) for q, s, bw, bh in tg.get('look_box', [])))

    def flat_look(self, cam, xy):
        eye = cam[0]
        return math.degrees(math.atan2(float(eye[2]) - float(self.ground_at(xy)), max(float(np.hypot(*np.asarray(xy, float) - eye[:2])), 0.1)))

    def finish_report(self, tr, xy, share, kind, cam, image_kind='zoom', body=None):
        tr['pin_body'] = None if body is None else np.asarray(body, float).copy()
        self.at_home(tr, float(self.hist[-1][0]) if self.hist else 0.0)
        tr['fix'] = None
        if body is None and any((o is not tr and o['reported'] and (np.hypot(*o['xy'] - xy) < SAME_REPORTED_M) for o in self.tracks)):
            tr['reported'], tr['dup'] = (True, True)
            self.tracks = [x for x in self.tracks if x is not tr]
            self.sync_people()
            return
        tr['xy'] = tr['pin'] = np.asarray(xy, float)
        tr['pin_side'] = math.atan2(float(cam[0][1] - xy[1]), float(cam[0][0] - xy[0]))
        tr['rays'] = []
        tr['reported'] = True
        here = np.asarray(self.hist[-1][1][:2], float) if self.hist else np.asarray(cam[0][:2], float)
        tr['rooted'] = self.crown_in(xy)
        tr['still'], tr['calm_t'] = (bool(float(np.hypot(*here - np.asarray(xy, float))) <= STOP_NEAR_M), None)
        if UNDER_MODEL and self.under_q is not None and self.under_w is not None:
            found_ = np.hypot(self.maps.xy[..., 0] - xy[0], self.maps.xy[..., 1] - xy[1]) <= 1.5
            self.under_q[found_] = self.under_q[found_] * 0.3
            self.under_w[found_] = 1.0
        self.sync_people()
        self.pending = (image_kind, share, float(xy[0]), float(xy[1]), kind)

    def note_companion(self, tr, c, body, spot, t):
        cam0, focal0, kind0 = (c['cam'], c['focal'], c['kind'])
        frames = [(float(c.get('t', t)), cam0, focal0, 256.0 if kind0 == 'thermal' else 240.0, None, c.get('all_now_box', c['box']), list(c.get('around') or []))]
        tg = self.target if self.target is not None and self.target.get('track') is tr else None
        for tf_, cam_, boxes_ in tg.get('recent_t', []) if tg is not None else []:
            if t - tf_ <= 1.6:
                frames.append((tf_, cam_, THERMAL_F, 256.0, boxes_, None, None))
        spot = np.asarray(spot, float)
        cands, n_other = ([], 0)
        for tf_, cam_, focal_, cv_, boxes_, mainbox, others in frames:
            if mainbox is None:
                uv = self.project(cam_, body, focal=focal_, cv=cv_)
                if uv is None:
                    continue
                u, v = uv
                inside = [b for b in boxes_ if b[0] <= u <= b[2] and b[1] <= v <= b[3]]
                if not inside:
                    continue
                mainbox = max(inside, key=lambda b: b[4])[:4]
                others = [b for b in boxes_ if box_iou(b[:4], mainbox) < 0.2]
            x0, y0, x1, y1 = mainbox
            w, h = (max(x1 - x0, 1.0), max(y1 - y0, 1.0))
            for b in others:
                if b[4] < COMPANION_SCORE:
                    continue
                n_other += 1
                bx, by = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
                if abs(bx - (x0 + x1) / 2.0) > 2.5 * w or abs(by - (y0 + y1) / 2.0) > h:
                    continue
                ray = self.pixel_ray(cam_, bx, by, focal=focal_, cv=cv_)
                if ray[2] > -0.001:
                    continue
                k = (float(body[2]) - float(cam_[0][2])) / float(ray[2])
                if not 0.0 < k < 150.0:
                    continue
                q = np.asarray((cam_[0] + k * ray)[:2], float)
                d = float(np.hypot(*q - spot))
                if COMPANION_MIN_M <= d <= COMPANION_MAX_M:
                    cands.append((d, q, b))
        if not cands:
            if WPAIR & 2 and (not n_other) and tr.get('pair_v') is None and (not self.crown_in(spot)):
                dv_ = spot - np.asarray(cam0[0][:2], float)
                nv_ = float(np.hypot(*dv_))
                if nv_ > 1.0:
                    tr['pair_v'], tr['pair_hyp'] = (dv_ / nv_ * WPAIR_M[2], True)
                    self.log.append(('pair-hyp', round(float(t), 1), tr['id'], [round(float(v), 2) for v in tr['pair_v']]))
            if TRACE:
                self.log.append(('companion-no', round(float(t), 1), tr['id'], 'no other box 0.5+' if not n_other else 'none beside / 0.5-2.6 m', len(frames), n_other))
            return
        best = max(cands, key=lambda x: (sum((float(np.hypot(*x[1] - y[1])) <= 0.8 for y in cands)), -x[0]))
        support = sum((float(np.hypot(*best[1] - y[1])) <= 0.8 for y in cands))
        best = (best[0], np.mean([y[1] for y in cands if float(np.hypot(*best[1] - y[1])) <= 0.8], axis=0), best[2])
        d, qxy, b = best
        for o in self.tracks:
            if o is tr or not o['reported'] or o.get('pin') is None:
                continue
            dp = float(np.hypot(*np.asarray(o['pin'], float) - qxy))
            if dp < COMPANION_PIN_M:
                if TRACE:
                    self.log.append(('companion-no', round(float(t), 1), tr['id'], 'on a reported pin', o['id'], round(dp, 2)))
                return
            if not self.is_still(o) and float(np.hypot(*np.asarray(o['pin'], float) - spot)) < COMPANION_WALK_M:
                if TRACE:
                    self.log.append(('companion-no', round(float(t), 1), tr['id'], 'free reported man near', o['id'], round(float(np.hypot(*np.asarray(o['pin'], float) - spot)), 1)))
                return
        cell = self.maps.cell(qxy)
        if not (self.maps.inside[cell] and self.maps.edge_d[cell] >= FIELD_IN_M):
            return
        tr2 = min((o for o in self.tracks if o is not tr and (not o['reported']) and (not o.get('dead')) and (float(np.hypot(*o['xy'] - qxy)) <= 1.2)), key=lambda o: float(np.hypot(*o['xy'] - qxy)), default=None)
        if tr2 is None:
            tr2 = self.track_of(qxy, new=True)
        tr2['fix'], tr2['fix_g'] = (qxy.copy(), float(body[2]) - 0.6)
        tr2['xy'] = qxy.copy()
        tr2['warm'], tr2['weak'], tr2['blank'] = (True, False, False)
        tr2.pop('held', None)
        tr2['n'] = max(tr2['n'], 3)
        tr2['best'] = max(tr2.get('best', 0.0), float(b[4]))
        tr2['companion_of'] = tr['id']
        tr2['comp_xy'] = np.asarray(qxy, float).copy()
        self.apart.add(frozenset((tr['id'], tr2['id'])))
        self.companion_next = (tr2, float(t))
        tr2['comp_t'] = float(t)
        if WPAIR & 1 and tr.get('pair_v') is None and d <= WPAIR_M[0]:
            tr['pair_v'] = np.asarray(qxy, float) - spot
            self.log.append(('pair-comp', round(float(t), 1), tr['id'], [round(float(v), 2) for v in tr['pair_v']]))
        self.log.append(('companion', round(float(t), 1), tr['id'], tr2['id'], round(d, 2), round(float(b[4]), 2), [round(float(v), 2) for v in qxy], support))

    def near_still(self, xy):
        if not STILL_RULE:
            return None
        got = [o for o in self.tracks if o['reported'] and o.get('still') and (not o.get('rooted')) and (o.get('pin') is not None) and (float(np.hypot(*np.asarray(o['pin'], float) - np.asarray(xy, float))) < WALK_ZONE_M)]
        return got or None

    def is_still(self, o):
        return bool(STILL_RULE and (o.get('rooted') or o.get('still')))

    def keep_still(self, xy, t):
        for o in self.tracks:
            if o['reported'] and o.get('still') and (o.get('pin') is not None):
                if float(np.hypot(*np.asarray(o['pin'], float) - xy)) > CALM_AWAY_M:
                    if o.get('calm_t') is None:
                        o['calm_t'] = float(t)
                    elif t - o['calm_t'] >= CALM_FREE_S:
                        o['still'], o['calm_t'] = (False, None)
                else:
                    o['calm_t'] = None

    def do_probe(self, state, a, t, tg, tr):
        pr = tg['probe']
        xy = state[POS][:2]
        if pr['since'] is None:
            pr['since'] = t
        cam, focal = (pr['cam'], pr['focal'])
        x0, y0, x1, y1 = pr['box']
        wide = x1 - x0 > 1.3 * (y1 - y0)
        marks = [(x0 + f_ * (x1 - x0), y0 + 0.6 * (y1 - y0)) for f_ in (0.5, 0.25, 0.75)] if wide else [((x0 + x1) / 2, y0 + 0.3 * (y1 - y0)), ((x0 + x1) / 2, y0 + 0.65 * (y1 - y0))]
        look = pr['est'] - cam[0][:2]
        far = float(np.hypot(*look))
        look = look / max(far, 1e-06)
        if len(pr['hits']) >= len(marks) or t - pr['since'] > PROBE_GIVE_UP_S:
            hits = pr['hits']
            spot = None
            if hits:
                along = np.array([float((h_[:2] - cam[0][:2]) @ look) for h_ in hits])
                near = [h_ for h_, d_ in zip(hits, along) if d_ <= along.min() + PROBE_AGREE_M]
                if len(near) >= 2 or (not LASER_ALWAYS and along.min() <= far + 0.5):
                    spot = np.mean(np.array(near)[:, :2], axis=0) + (0.2 if wide else 0.15) * look
            down = self.flat_look(cam, pr['est'])
            tg['probe'], tg['probed'] = (None, True)
            tg.setdefault('zres', []).append('laser' if spot is not None else 'laser-none')
            if spot is None and (not LASER_ALWAYS) and (down >= FLAT_LAST_DEG or tr['tried'] >= 2):
                spot = pr['est']
            if spot is None:
                tg['no_flat'] = True
            if spot is not None and self.pending is None:
                if VERIFY_AFTER_LASER:
                    body = np.mean(np.array(near), axis=0)
                    tg['verify'] = {'spot': np.asarray(spot, float), 'body': np.asarray(body, float), 'kind': pr['kind'], 'since': t, 'tries': 0, 'size': ((x1 - x0) / focal, (y1 - y0) / focal), 'thermal': bool(pr.get('thermal'))}
                    tr['fix'], tr['fix_g'] = (np.asarray(spot, float), float(body[2]) - 0.6)
                    self.place(tr)
                else:
                    self.finish_report(tr, np.asarray(spot, float), pr['share'], pr['kind'], cam)
            self.hold(state, a, tg['at'])
            return
        u, v = marks[len(pr['hits'])]
        ray = self.pixel_ray(cam, u, v, focal=focal, cv=pr.get('cv', 240.0))
        reach = float(np.hypot(*pr['est'] - cam[0][:2])) / max(float(np.hypot(ray[0], ray[1])), 1e-06)
        aim = cam[0] + ray * reach
        d = aim[:2] - xy
        err = self.steer(a, state, math.degrees(math.atan2(d[0], d[1])))
        cam_h = float(state[2]) - CAMERA_BELOW_M
        tilt = -math.degrees(math.atan2(cam_h - aim[2], max(float(np.hypot(*d)), 0.5)))
        self.tilt(a, tilt)
        self.hold(state, a, tg['at'])
        aimed = abs(err) < PROBE_TOL_DEG and abs(float(state[TILT]) - tilt) < PROBE_TOL_DEG and (abs(self.yaw_rate()) < 2.0) and (float(np.hypot(*state[4:6])) < 0.3)
        pr['aimed'] = (pr['aimed'] if pr['aimed'] is not None else t) if aimed else None
        lp = state[LASER_POINT].copy()
        fresh = tg.get('last_laser') is None or float(np.linalg.norm(lp - tg['last_laser'])) > 1e-06
        tg['last_laser'] = lp
        if aimed and t - pr['aimed'] >= PROBE_AIM_S and fresh and (int(round(state[LASER_STATUS])) == 0) and (state[LASER_RANGE] > 0) and (np.hypot(*lp[:2] - pr['est']) <= PROBE_NEAR_M):
            pr['hits'].append(np.asarray(lp, float))
            pr['aimed'] = None

    def look_thermal(self, image, cam, t_frame):
        tg = self.target
        if tg is not None and tg.get('homecheck') is not None:
            warm = self.boxes('thermal', image)
            self.frames = (self.frames + [(float(t_frame), cam, [b[:4] for b in warm if b[4] >= HOME_BOX_SCORE], THERMAL_F, 256.0)])[-300:]
            for b in warm:
                if b[4] >= HOME_BOX_SCORE:
                    self.pin_owner(cam, b, focal=THERMAL_F, cv=256.0, t=t_frame, among=warm)
            return
        if tg is None or tg['arrived'] is None or tg.get('aimed_since') is None or (t_frame < tg['aimed_since']):
            if FROM_LOOK and tg is not None and (tg['arrived'] is not None) and self.cover_field and len(self.maps.crowns):
                self.side_sightings(cam, self.boxes('thermal', image), t_frame, tg['track'])
            return
        tr = tg['track']
        if tr['reported'] or self.reports >= MAX_REPORTS:
            return
        if V2_LOOK:
            tg['tlooks_n'] += 1
            warm = self.boxes('thermal', image)
            self.frames = (self.frames + [(float(t_frame), cam, [b[:4] for b in warm if b[4] >= HOME_BOX_SCORE], THERMAL_F, 256.0)])[-300:]
            free = [b for b in warm if not (b[4] >= HOME_BOX_SCORE and self.pin_owner(cam, b, focal=THERMAL_F, cv=256.0, t=t_frame, among=warm) is not None)]
            if self.second_due(tg, tr, warm):
                self.counts['second_would'] += 1
                if TREE_DET == 2 and self.tdet2 is not None:
                    free = self.second_opinion(cam, image, free, t_frame)
            if any((int(b[5]) != 0 and float(b[4]) >= BEAST_RIVAL_SCORE and (math.hypot((b[0] + b[2]) / 2 - 320.0, (b[1] + b[3]) / 2 - 256.0) <= BEAST_NEAR_PX) for b in self.seen_all.get('thermal', []))):
                tg['beast_seen'] = tg.get('beast_seen', 0) + 1
            tg['all_now'] = [b[:5] for b in warm]
            tg['recent_t'] = (tg.get('recent_t', []) + [(float(t_frame), cam, [b[:5] for b in warm])])[-4:]
            self.read_look2(tg, tr, cam, THERMAL_F, free, t_frame, 'thermal')
            if FROM_LOOK and self.cover_field and len(self.maps.crowns):
                self.side_sightings(cam, warm, t_frame, tr)
            if tg.get('from') is not None and tg['seen'] == 0 and (tg['tlooks_n'] >= FROM_BLANK_N):
                tg['no_flat'] = True
            if tg.get('from') is not None and tg.get('lowbox', 0) >= FROM_LOWBOX_N and (tg.get('centred') is None):
                tg['no_flat'] = True
            return
        if tg.get('probe') is not None or tg.get('no_flat'):
            return
        found = self.boxes('thermal', image)
        if tg.get('verify') is not None:
            if tg['verify'].get('thermal') and self.pending is None:
                free = [b for b in found if not (b[4] >= HOME_BOX_SCORE and self.pin_owner(cam, b, focal=THERMAL_F, cv=256.0, t=t_frame) is not None)]
                self.look_verify(tg, tr, cam, THERMAL_F, free, t_frame, kind='thermal')
            return
        best = None
        for x0, y0, x1, y1, s in found:
            if s < THERMAL_SCORE or max(x1 - x0, y1 - y0) < THERMAL_MIN_PX:
                continue
            if self.pin_owner(cam, (x0, y0, x1, y1), focal=THERMAL_F, cv=256.0, t=t_frame) is not None:
                continue
            q = self.spot_on(cam, self.pixel_ray(cam, *self.foot(x0, y0, x1, y1), focal=THERMAL_F, cu=320.0, cv=256.0), tr)
            if q is None or not self.maps.plausible(q[:2]):
                continue
            d = float(np.hypot(*q[:2] - tr['xy']))
            if d < 2.5 and (best is None or d < best[0]):
                best = (d, (x0, y0, x1, y1), np.asarray(q[:2], float), s)
        tg['tlooks_n'] += 1
        tg.setdefault('zres', []).append('T+' if best is not None else 'T-')
        if best is None:
            self.zz_in_hand(tg, tr)
            return
        _, (x0, y0, x1, y1), txy, ts = best
        earlier = [q for q in tr.get('tlooks_past', []) + tg['tlooks'] if np.hypot(*q - txy) < LOOKS_AGREE_M]
        tg['tlooks'].append(txy)
        tg['seen'] += 1
        if self.pending is not None:
            return
        lz = tg.get('last_zoom')
        if lz is not None and len(lz) >= 7 and lz[6] and (self.zoom_wait is None) and (np.hypot(*lz[1] - txy) < SENSES_AGREE_M):
            kind, image_kind, share, xy = ('TZ', 'zoom', lz[0], lz[1])
            if (LASER_ALWAYS or self.flat_look(lz[2], xy) < FLAT_LOOK_DEG) and (not tg.get('probed')) and (tg.get('probe') is None):
                tg['probe'] = {'cam': lz[2], 'focal': lz[3], 'box': lz[4], 'share': share, 'kind': kind, 'est': np.asarray(xy, float), 'hits': [], 'stage': 0, 'since': None, 'aimed': None}
                return
            if LASER_ALWAYS:
                self.zz_in_hand(tg, tr)
                return
        elif LASER_ALWAYS and (self.night or (tr.get('zooms_past', 0) + tg['zooms'] >= 2 and (not tg.get('colour_ok')))) and (len(earlier) >= TT_EARLIER) and (ts >= TT_SCORE) and (max(x1 - x0, y1 - y0) >= TT_MIN_PX) and (self.zoom_wait is None) and (x0 >= 3) and (y0 >= 3) and (x1 <= 637) and (y1 <= 509) and (not tg.get('probed')) and (not self.beast_rival('thermal', (x0, y0, x1, y1))):
            tg['probe'] = {'cam': cam, 'focal': THERMAL_F, 'cv': 256.0, 'box': (x0, y0, x1, y1), 'share': None, 'kind': 'TT', 'thermal': True, 'est': np.mean(np.array(earlier + [txy]), axis=0), 'hits': [], 'stage': 0, 'since': None, 'aimed': None}
            return
        elif ALLOW_TT and len(earlier) >= TT_EARLIER and (ts >= TT_SCORE) and (max(x1 - x0, y1 - y0) >= TT_MIN_PX) and (tr.get('zooms_past', 0) + tg['zooms'] >= 2) and (not tg.get('colour_ok')) and (self.zoom_wait is None) and (x0 >= 3) and (y0 >= 3) and (x1 <= 637) and (y1 <= 509):
            kind, image_kind = ('TT', 'feed')
            share, xy = (((x0 + x1) / 2 / 640, (y0 + y1) / 2 / 512, (x1 - x0) / 640, (y1 - y0) / 512), np.mean(np.array(earlier + [txy]), axis=0))
        else:
            self.zz_in_hand(tg, tr)
            return
        if any((o is not tr and o['reported'] and (np.hypot(*o['xy'] - xy) < SAME_REPORTED_M) for o in self.tracks)):
            tr['reported'], tr['dup'] = (True, True)
            self.tracks = [x for x in self.tracks if x is not tr]
            self.sync_people()
            return
        lasers = tg['lasers']
        if lasers:
            lxy = np.median(np.array(lasers)[:, :2], axis=0)
            if np.hypot(*lxy - xy) < 0.8:
                xy = 0.5 * (lxy + xy)
        tr['xy'] = tr['pin'] = np.asarray(xy, float)
        tr['pin_side'] = math.atan2(float(cam[0][1] - xy[1]), float(cam[0][0] - xy[0]))
        tr['rays'] = []
        tr['reported'] = True
        self.sync_people()
        self.pending = (image_kind, share, float(xy[0]), float(xy[1]), kind)

    def zz_in_hand(self, tg, tr):
        lz = tg.get('last_zoom')
        if not tg.get('zz_ready') or lz is None or len(lz) < 7 or (not lz[6]) or (tg['tlooks_n'] < THERMAL_LOOKS) or (self.zoom_wait is not None) or (self.pending is not None) or tr['reported'] or (tg.get('probe') is not None):
            return
        tg['zz_ready'] = False
        share, zxy, zcam, zfocal, zbox = (lz[0], lz[1], lz[2], lz[3], lz[4])
        xy = np.mean(np.array([q for q, _s in tg['looks'] if np.hypot(*q - zxy) < LOOKS_AGREE_M]), axis=0)
        tg['zres'].append('ZZ-held')
        lasers = tg['lasers']
        if lasers:
            lxy = np.median(np.array(lasers)[:, :2], axis=0)
            if np.hypot(*lxy - xy) < 0.8:
                xy = 0.5 * (lxy + xy)
        if LASER_ALWAYS or (self.flat_look(zcam, xy) < FLAT_LOOK_DEG and (not tg.get('probed'))):
            if tg.get('probed') and LASER_ALWAYS:
                return
            tg['probe'] = {'cam': zcam, 'focal': zfocal, 'box': zbox, 'share': share, 'kind': 'ZZ', 'est': np.asarray(xy, float), 'hits': [], 'stage': 0, 'since': None, 'aimed': None}
            return
        self.finish_report(tr, xy, share, 'ZZ', zcam)

    def report(self, a):
        if self.pending is None or self.held[I_REPORT] > 0.5:
            return
        image, (cx, cy, w, h), e, n, kind = self.pending[:5]
        cls_ = float(self.pending[5]) if len(self.pending) > 5 else 0.0
        self.kinds.append(kind)
        self.sizes.append(self.last_size)
        d_p1 = min((math.hypot(float(e) - px, float(n) - py) for px, py in self.p1_pts), default=1e9)
        self.p1_pts.append((float(e), float(n)))
        if P1_RULE and d_p1 < P1_M:  # u145T: same place as an earlier press = the same person (a repeat): withhold, keep every other effect
            self.p1_hold = True
            self.loc_log.append({'t': round(float(self.hist[-1][0]) if self.hist else -1.0, 2), 'p1_withheld': [round(float(e), 3), round(float(n), 3)], 'd': round(float(d_p1), 3)})
        else:
            a[I_REPORT] = 1.0
        a[I_CLASS], a[I_IMAGE] = (cls_, 1.0 if image == 'zoom' else 0.0)
        a[I_CX], a[I_CY], a[I_W], a[I_H] = (cx, cy, w, h)
        a[I_EAST], a[I_NORTH] = (np.clip(e / 100.0, -1, 1), np.clip(n / 100.0, -1, 1))
        a[I_ZOOM] = 0.0
        self.reports += 1
        self.pending = None

    def yaw_rate(self):
        h = self.hist
        if len(h) < 2 or h[-1][0] - h[-2][0] <= 1e-06:
            return 0.0
        return wrap(h[-1][2] - h[-2][2]) / (h[-1][0] - h[-2][0])

    def steer(self, a, state, want):
        err = wrap(want - float(state[HEAD]))
        rate = YAW_KP * err - YAW_KD * self.yaw_rate()
        a[I_TURN] = np.clip(rate / YAW_MAX_DPS, -1.0, 1.0)
        return err

    def home_mask(self):
        m = self.maps
        if not m.people:
            return m.flyable
        ppl = np.zeros(m.shape, bool)
        r = m.keep_off()
        for x, y in m.people:
            c = m.cell((x, y))
            if r[c] > 0:
                ppl[c] = True
        return m.flyable & ~binary_dilation(ppl, structure=m.person_k) if ppl.any() else m.flyable

    def hold(self, state, a, point):
        err = np.asarray(point, float) - state[POS][:2]
        v = 0.8 * err
        sp = float(np.hypot(*v))
        if sp > 1.5:
            v *= 1.5 / sp
        h = math.radians(float(state[HEAD]))
        a[0] = np.clip((v[0] * math.sin(h) + v[1] * math.cos(h)) / 5.0, -1.0, 1.0)
        a[1] = np.clip((v[0] * math.cos(h) - v[1] * math.sin(h)) / 5.0, -1.0, 1.0)
        rise = CRUISE_M - state[7]
        a[2] = np.clip(rise / (3.0 if rise >= 0 else 2.0), -1.0, 1.0)

    def govern(self, state, a):
        m = self.maps
        xy = np.asarray(state[POS][:2], float)
        v = np.asarray(state[4:6], float)
        h = math.radians(float(state[HEAD]))
        sn, cs = (math.sin(h), math.cos(h))
        cmd = 5.0 * np.array([a[0] * sn + a[1] * cs, a[0] * cs - a[1] * sn])

        def safe(c):
            p, vel = (xy.copy(), v.copy())
            for _ in range(8):
                vel = vel + np.clip(c - vel, -0.5, 0.5)
                p = p + 0.25 * vel
                if not m.hard[m.cell(p)]:
                    return False
            return True
        if safe(cmd):
            return
        for scale in (0.5, 0.0):
            if safe(cmd * scale):
                a[0], a[1] = (a[0] * scale, a[1] * scale)
                return
        cells = np.argwhere(m.flyable)
        if not len(cells):
            a[0] = a[1] = 0.0
            return
        d = m.point(cells[int(np.argmin(np.hypot(*(cells - np.array(m.cell(xy))).T)))]) - xy
        n = float(np.hypot(*d))
        w = d / n * 3.0 if n > 1e-06 else np.zeros(2)
        a[0] = np.clip((w[0] * sn + w[1] * cs) / 5.0, -1.0, 1.0)
        a[1] = np.clip((w[0] * cs - w[1] * sn) / 5.0, -1.0, 1.0)

    def hover(self, state, a):
        a[0] = a[1] = 0.0
        rise = CRUISE_M - state[7]
        a[2] = np.clip(rise / (3.0 if rise >= 0 else 2.0), -1.0, 1.0)

    def fly_to(self, state, a, goal, mask='allowed', near=1.2, face=None, soft=False):
        m = self.maps
        xy = state[POS][:2]
        goal = np.asarray(goal, float)
        if np.hypot(*goal - xy) < near:
            self.hover(state, a)
            return True
        if not m.flyable[m.cell(xy)] and float(np.hypot(*xy)) > 2.0:
            cells = np.argwhere(m.flyable)
            if len(cells):
                back = m.point(cells[int(np.argmin(np.hypot(*(cells - np.array(m.cell(xy))).T)))]) - xy
                n = float(np.hypot(*back))
                east, north = back / max(n, 1e-06) * min(OFF_GROUND_MPS, n + 0.5)
                h = math.radians(state[HEAD])
                a[0] = np.clip((east * math.sin(h) + north * math.cos(h)) / 5.0, -1.0, 1.0)
                a[1] = np.clip((east * math.cos(h) - north * math.sin(h)) / 5.0, -1.0, 1.0)
                rise = CRUISE_M - state[7]
                a[2] = np.clip(rise / (3.0 if rise >= 0 else 2.0), -1.0, 1.0)
                self.leg = None
                return False
        key = (round(float(goal[0]), 2), round(float(goal[1]), 2), m.version, mask)
        if self.leg is None or self.leg[0] != key:
            if mask == 'allowed':
                path = m.path(xy, goal, None)
            else:

                def length(q):
                    return float(sum((np.hypot(*b - a_) for a_, b in zip([np.asarray(xy, float)] + q[:-1], q))))
                path = m.path(xy, goal, self.home_mask())
                careful = m.path(xy, goal, m.allowed())
                if careful and (not path or length(careful) <= 1.15 * length(path) + 3.0):
                    path = careful
                if not path:
                    path = m.path(xy, goal, m.flyable)
            self.leg = (key, path)
        path = self.leg[1]
        if not path:
            if self.mode != 'home':
                self.mode = 'next'
            self.hover(state, a)
            return False
        while len(path) > 1 and np.hypot(*path[0] - xy) < 1.0:
            path.pop(0)
        tgt = path[0]
        to_go = tgt - xy
        dist = float(np.hypot(*to_go))
        want = math.degrees(math.atan2(to_go[0], to_go[1])) if dist > 1.0 else float(state[HEAD])
        facing_free = False
        if face is not None and FACE_TARGET_M > 0.0 and float(np.hypot(*goal - xy)) <= FACE_TARGET_M:
            fd = np.asarray(face[:2], float) - xy
            if float(np.hypot(*fd)) > 1.0:
                want = math.degrees(math.atan2(fd[0], fd[1]))
                facing_free = True
                fz = float(face[2]) if len(face) > 2 else float(self.ground_at(face[:2])) + 0.8
                self.tilt(a, -math.degrees(math.atan2(float(state[2]) - CAMERA_BELOW_M - fz, max(float(np.hypot(*fd)) - CAMERA_FORWARD_M, 0.5))))
        err = self.steer(a, state, want)
        facing = 1.0 if facing_free else max(0.25, math.cos(math.radians(min(abs(err), 90.0))) ** 2)
        speed = min(MAX_MPS * facing, math.sqrt(2.0 * BRAKE_MPS2 * max(dist, 0.0)) + 0.3)
        if soft and APPROACH_A > 0.0 and len(path) == 1:
            d_g = float(np.hypot(*(goal - xy)))
            speed = min(MAX_MPS * facing, math.sqrt(2.0 * APPROACH_A * max(d_g - APPROACH_D0, 0.0)) + APPROACH_V0)
        east, north = to_go / max(dist, 1e-06) * speed
        h = math.radians(state[HEAD])
        a[0] = np.clip((east * math.sin(h) + north * math.cos(h)) / 5.0, -1.0, 1.0)
        a[1] = np.clip((east * math.cos(h) - north * math.sin(h)) / 5.0, -1.0, 1.0)
        rise = CRUISE_M - state[7]
        a[2] = np.clip(rise / (3.0 if rise >= 0 else 2.0), -1.0, 1.0)
        return False
