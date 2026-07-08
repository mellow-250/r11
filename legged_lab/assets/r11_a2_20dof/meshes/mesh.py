import os
import pymeshlab

def auto_target_faces(num_faces: int) -> int:
    """
    按面数自适应简化目标：
    - >400k 面：保留 10%
    - >200k 面：保留 20%
    - >100k 面：保留 30%
    - >50k 面 ：保留 40%
    - >20k 面 ：保留 50%
    - <=50k 面：基本保持 (80%)
    """
    if num_faces > 400_000:
        ratio = 0.10
    elif num_faces > 200_000:
        ratio = 0.20
    elif num_faces > 100_000:
        ratio = 0.20
    elif num_faces > 50_000:
        ratio = 0.30
    elif num_faces > 20_000:
        ratio = 0.4
    elif num_faces > 10_000:
        ratio = 0.5
    else:
        ratio = 0.80
    return max(int(num_faces * ratio), 4)


def optimize_mesh_file(input_file, output_file):
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(input_file)
    mesh = ms.current_mesh()
    num_faces = mesh.face_number()

    print(f"\n处理文件: {input_file}")
    print(f"  原始面数: {num_faces}")

    target_faces = auto_target_faces(num_faces)
    if target_faces < num_faces:
        print(f"  开始简化 -> 目标面数: {target_faces}")
        # ms.simplification_quadric_edge_collapse_decimation(
        #     targetfacenum=target_faces,
        #     preservenormal=True,
        #     preserveboundary=True,
        #     preservetopology=True,
        #     qualitythr=0.3
        # )
        ms.meshing_decimation_quadric_edge_collapse(
            targetperc=0.1,  # 简化到原网格的50%
            qualitythr=0.5,
            preserveboundary=True
        )
        new_faces = ms.current_mesh().face_number()
        print(f"  简化完成，新面数: {new_faces}")
    else:
        print("  面数较少，无需简化")

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    ms.save_current_mesh(output_file, binary=True)
    print(f"  已导出: {output_file}")


def optimize_mesh_folder(input_folder, output_folder):
    print(f"开始处理文件夹: {input_folder}")
    print(f"输出到: {output_folder}")
    
    supported_extensions = {'.stl', '.obj', '.ply', '.off'}
    all_files = []
    for root, _, files in os.walk(input_folder):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in supported_extensions:
                all_files.append(os.path.join(root, file))

    print(f"总共找到 {len(all_files)} 个 mesh 文件")

    for f in all_files:
        rel_path = os.path.relpath(f, input_folder)
        out_path = os.path.join(output_folder, rel_path)
        try:
            optimize_mesh_file(f, out_path)
        except Exception as e:
            print(f"  处理 {f} 出错: {e}")


if __name__ == "__main__":
    input_folder = "/home/jeff/Desktop/humanoid_project/assets/robots/sls_r11_a2/meshes"
    output_folder = "/home/jeff/Desktop/humanoid_project/assets/robots/sls_r11_a2/meshes"

    optimize_mesh_folder(input_folder, output_folder)
