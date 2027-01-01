// Names accepted on editable structural outlines. Registration supplies no
// geometry, measurement, or recognition capability.
export const objectNames = `
    airplane apple backpack banana baseball_bat baseball_glove bear bed bench bicycle bird boat book
    bottle bowl broccoli bus cake car carrot cat cell_phone chair clock couch cow cup dining_table
    dog donut elephant fire_hydrant fork frisbee giraffe hair_drier handbag horse hot_dog keyboard
    kite knife laptop microwave motorcycle mouse orange oven parking_meter person pizza potted_plant
    refrigerator remote sandwich scissors sheep sink skateboard skis snowboard spoon sports_ball
    stop_sign suitcase surfboard teddy_bear tennis_racket tie toaster toilet toothbrush
    traffic_light train truck tv umbrella vase wine_glass zebra
`.trim().split(/\s+/);

const detailNames = `
    adjacent_panel advertising_banner aircraft_wing arm armrest_brace awning back_rail back_slat back_wall backdrop
    backrest backsplash banana_flower base_cabinets basket_stack batting_helmet bear_head bench_leg bird_beak bird_head bird_leg
    blanket blinds boat_reflection body_stripe book_group book_row bookcase bottle_cap bottle_label bottle_neck bow bowl_foot bowl_interior bowl_rim bucket
    bucket_opening bucket_rim building burner bus_wheel bus_window cabin_window cabinet cabinet_door cap cargo_rack
    cargo_bed cargo_door cat_back cat_ear cat_head cat_leg cat_muzzle cat_paw cat_tail
    caster catcher_helmet ceiling chair_post chair_seat chair_spindle chest clamp cleat clock_face clock_hand closed_eye
    coffee_maker coffee_pot collar_tag container_lid control_panel cooking_pot cooktop countertop cup_handle cup_opening cup_rim
    cover_panel crosswalk cushion cutting_board desk_lamp dirt_track dish dish_rim display distant_building
    door_divider door_frame door_knob door_note doorway drain drawer drawer_unit dried_leaf drink duvet ear
    earth_bank engine_intake eye fabric_fold face_guard field_fence floor_debris floor_drain
    flower_bract footboard footrest fork_tine foreground_counter foreleg freight_car front_wheel fruit_stem
    giraffe_head giraffe_neck glass_bowl glass_foot glass_rim glass_stem grass_tuft
    ground gunwale hair handlebar handrail hat head headboard headboard_rail headlight hindleg horizontal_slats hull
    ice_dispenser infield_dirt jet_engine keycap keypad kitchen_cabinets lamp_stand landing_gear
    lawn leaf leaf_stalk lens_cap lens_cap_rim lining lower_door mane market_stall market_table mattress
    microwave_window mirror mirror_frame monitor_shelf monitor_stand mouse_button music_stand muzzle
    navigation_pad nose outfield_grass oven_door oven_window packing_tape paper_note paper_roll
    paper_stack parcel parcel_flap parked_car pasture paving paw person_arm person_on_screen piano
    piano_bench picture picture_frame pillow plate pot pot_handle pot_lid quilt racket_handle racket_strings racket_throat rear_wheel remote_button remote_keypad road rock_pile
    round_container screen scroll_wheel seat_frame seat_opening seat_ring sheep_head sheep_leg shelf
    signal_lens signal_visor shelving shelving_unit shin_guard shipping_label shirt shoe shrub side_wall sidecar
    sidecar_chassis sink_basin sink_drain ski_runner sky snow snowmobile snowmobile_hood
    snowmobile_track speaker stall_post stone_ledge stove_knob stovetop strap streetlight suitcase_front
    suitcase_handle suitcase_lid suitcase_rail support_leg sweater table_leg tail tail_fin tarmac terminal tile_floor tissue toilet_base
    toilet_bowl toilet_drain toilet_lid toilet_opening toilet_rim torso train_undercarriage train_window trousers tv_cabinet
    umbrella_panel umbrella_shaft upper_cabinets upper_door utensil_handle utility_pole wake wall_art wall_light washing_machine washing_machine_door washing_machine_window waste_bin water wheel window_blinds
    window_mullion window_pane window_sill windshield wooden_platform wrapping zebra_leg
`.trim().split(/\s+/);

export const objectRoles = Object.fromEntries(
  [...objectNames, ...detailNames].map(id => [id, [id.replaceAll("_", " ")]])
);
