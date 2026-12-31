# Compact groups after removing camera drift

Follow-up after 81 of 112 seed locations from the first grouping rule fell on background in shards 6–7. The RGB-only renderer also did better on those scenes. This method was specified while the first study's shard 9 evaluation was running, before inspecting any of its results. Use the same 16 disjoint movies, no new downloads. Treat the earlier 31 scenes as exploratory.

Use only the one-byte RGB plane motion and scene record budget from the image comparison. Estimate affine camera drift separately in each source. Take the strongest local residual at the source immediately before each of four queries, with no omissions. Bind 64 IDs and evaluate both the source and query fractions on the original seed instance. Score background seeds as zero. Compare groups selected by location, motion and color against nearest, location plus color, location plus motion, and the identical group at fixed screen positions. Report how often the seed is on a dynamic instance. For a rendered check, compare the share of absolute RGB tint change on the seed instance, with no credit for missing tints or background seeds. Use identical color increments and the same shared renderer.

Require a positive lower paired 95% bound on projected instance share versus nearest and versus fixed positions to claim improved local tracking. Also require a positive lower bound over color selection to attribute membership improvement to motion. Require a positive lower bound over nearest for the tint share to claim improved edits. Evaluate equal scene means with the same bootstrap as CROSSING_PROTOCOL. No use of labels for selection. This does not establish physical part boundaries or global IDs.

    88b4be71353d0e5b5981d50a7e5f1a17445b36a6a72f089fe863d943a50b9bf3  motion/drift.py
    9411899200b5cf1434213af01f9e80422d4567d57acdbaa65798b96c88569569  motion/crossing_plane.py
    bd2b0c3bb201514c0a57c7039a82206d878a2902b2deac1f642182489593d7b7  motion/crossing_program.py
