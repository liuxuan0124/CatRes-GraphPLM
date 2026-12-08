
reinitialize
bg_color white
set ray_opaque_background, off
set orthoscopic, on
set antialias, 2
set specular, 0.2
set ambient, 0.55
set direct, 0.45
set reflect, 0.15
set depth_cue, 0
set cartoon_fancy_helices, 1
set cartoon_sampling, 14
set cartoon_smooth_loops, 1
set stick_quality, 18
set sphere_quality, 3
set label_font_id, 7
set label_size, 18
set label_color, black
set dash_gap, 0.3
set dash_width, 2.0
set dash_radius, 0.08
set_color col_backbone, [0.435, 0.686, 0.702]
set_color col_tp, [0.902, 0.494, 0.133]
set_color col_fp, [0.690, 0.480, 0.630]
set_color col_fn, [0.310, 0.470, 0.650]
set_color col_pocket, [0.498, 0.690, 0.412]
set_color col_ligand, [0.780, 0.486, 0.122]
set_color col_grayline, [0.700, 0.700, 0.700]
set_color col_label, [0.130, 0.130, 0.130]
load "/Users/liuxuan/Learning/project/CatRes-GraphPLM/Dataset/raw_dataset/PC/PDB/SavechainPDB/1b93-A.pdb", caseD
remove solvent
hide everything, all
show cartoon, polymer.protein
color col_backbone, polymer.protein
select ligand, hetatm and not solvent
show sticks, ligand
show spheres, ligand and inorganic
color col_ligand, ligand
select tp_res, (chain A and resi 19) or (chain A and resi 66) or (chain A and resi 71) or (chain A and resi 91) or (chain A and resi 98) or (chain A and resi 101)
select fp_res, (chain A and resi 107)
select fn_res, none
select key_res, tp_res or fp_res or fn_res
show sticks, key_res
color col_tp, tp_res
color col_fp, fp_res
color col_fn, fn_res
set label_outline_color, white
set label_position, [1.0, 1.0, 1.0]

set cartoon_transparency, 0.45, polymer.protein
select pocket, byres ((polymer.protein) within 3.5 of key_res) and not key_res
show sticks, pocket
color col_pocket, pocket
set stick_radius, 0.15, pocket
set stick_radius, 0.34, tp_res
set stick_radius, 0.30, fp_res
set stick_radius, 0.28, fn_res
set sphere_scale, 0.90, ligand
set label_size, 18
set label_color, col_label
label tp_res and name CA and chain A and resi 66, "Gly-66"
label tp_res and name CA and chain A and resi 71, "Asp-71"
label tp_res and name CA and chain A and resi 91, "Asp-91"
label fp_res and name CA and chain A and resi 107, "Arg-107"
orient key_res
zoom key_res, 5.0
clip slab, 42

ray 2400, 1800
png Figure4D_zoom.png, dpi=600
quit
