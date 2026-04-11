import subprocess
import os

ffmpeg_exe = r'C:\Users\Hasib\Desktop\project\ai_reel_generator\ai_reel_generator\.venv\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe'

def generate(name, vf):
    subprocess.run([ffmpeg_exe, '-y', '-f', 'lavfi', '-i', 'color=c=black:s=640x480', '-vf', vf, '-frames:v', '1', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if os.path.exists(name):
        print(f"{name}: {os.path.getsize(name)} bytes")

generate('test_1.jpg', "drawtext=text='Hello\nWorld':fontsize=50:fontcolor=white")
generate('test_2.jpg', "drawtext=text='Hello\\nWorld':fontsize=50:fontcolor=white")
generate('test_3.jpg', "drawtext=text='Hello\rWorld':fontsize=50:fontcolor=white")
generate('test_4.jpg', "drawtext=text='Hello\vWorld':fontsize=50:fontcolor=white")
generate('test_5.jpg', "drawtext=text='Hello\r\nWorld':fontsize=50:fontcolor=white")
generate('test_6.jpg', "drawtext=text='Hello\\\\nWorld':fontsize=50:fontcolor=white")
