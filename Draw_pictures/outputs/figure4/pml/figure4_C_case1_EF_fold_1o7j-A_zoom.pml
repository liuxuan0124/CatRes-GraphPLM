
reinitialize
bg_color white
set ray_opaque_background, off
set orthoscopic, 1
set antialias, 2
set ray_shadow, 0
set ambient, 0.72
set direct, 0.50
set specular, 0.12
set shininess, 15
set depth_cue, 0
set fog, 0
set cartoon_fancy_helices, 1
set cartoon_smooth_loops, 1
set cartoon_flat_sheets, 1
set_color protein_body, [0.812, 0.890, 0.890]
set_color pocket_gray, [0.541, 0.541, 0.541]
set_color tp_orange, [0.950, 0.560, 0.170]
set_color fp_purple, [0.690, 0.480, 0.630]
set_color fn_blue, [0.310, 0.470, 0.650]
set_color ligand_gold, [0.780, 0.560, 0.165]
load "/Users/liuxuan/Learning/project/CatRes-GraphPLM/Dataset/raw_dataset/EF_fold/PDB/SavechainPDB/1o7j-A.pdb", protein
remove solvent
hide everything, all
show cartoon, polymer.protein
color protein_body, polymer.protein
select ligand, hetatm and not solvent
show sticks, ligand
show spheres, ligand and inorganic
color ligand_gold, ligand
select tp_res, (chain A and resi 15) or (chain A and resi 29) or (chain A and resi 95) or (chain A and resi 96) or (chain A and resi 168) or (chain A and resi 284)
select fp_res, none
select fn_res, none
select key_res, tp_res or fp_res or fn_res
show sticks, key_res
show spheres, key_res and name CA
color tp_orange, tp_res
color fp_purple, fp_res
color fn_blue, fn_res
set stick_quality, 24
set sphere_quality, 3
set label_size, 12
set label_color, black
set label_outline_color, white
set label_position, [1.0, 1.0, 1.0]

set cartoon_transparency, 0.62, polymer.protein
select pocket, byres ((polymer.protein) within 5.5 of key_res) and not key_res
show lines, pocket
color pocket_gray, pocket
set line_width, 0.75, pocket
set stick_radius, 0.30, tp_res
set stick_radius, 0.28, fp_res or fn_res
set sphere_scale, 0.36, key_res and name CA
label tp_res and name CA and chain A and resi 15, "Thr15"
label tp_res and name CA and chain A and resi 29, "Tyr29"
label tp_res and name CA and chain A and resi 95, "Thr95"
label tp_res and name CA and chain A and resi 96, "Asp96"
label tp_res and name CA and chain A and resi 168, "Lys168"
orient key_res
zoom key_res, 7.0
clip slab, 42

ray 1800, 1500
png figure4_C_case1_EF_fold_1o7j-A_zoom.png, dpi=600
quit
