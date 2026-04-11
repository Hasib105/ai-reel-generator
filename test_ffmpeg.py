import subprocess
import os

ffmpeg_exe = r'C:\Users\Hasib\Desktop\project\ai_reel_generator\ai_reel_generator\.venv\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe'

vf_literal = "drawtext=text='Hello\nWorld':fontsize=50:fontcolor=white:x=10:y=10"
subprocess.run([ffmpeg_exe, '-y', '-f', 'lavfi', '-i', 'color=c=black:s=640x480', '-vf', vf_literal, '-frames:v', '1', 'test_literal.jpg'])

vf_escaped = "drawtext=text='Hello\\nWorld':fontsize=50:fontcolor=white:x=10:y=10"
subprocess.run([ffmpeg_exe, '-y', '-f', 'lavfi', '-i', 'color=c=black:s=640x480', '-vf', vf_escaped, '-frames:v', '1', 'test_escaped.jpg'])

vf_r_n = "drawtext=text='Hello\r\nWorld':fontsize=50:fontcolor=white:x=10:y=10"
subprocess.run([ffmpeg_exe, '-y', '-f', 'lavfi', '-i', 'color=c=black:s=640x480', '-vf', vf_r_n, '-frames:v', '1', 'test_rn.jpg'])

vf_unicode = "drawtext=text='Hello\u2028World':fontsize=50:fontcolor=white:x=10:y=10"
subprocess.run([ffmpeg_exe, '-y', '-f', 'lavfi', '-i', 'color=c=black:s=640x480', '-vf', vf_unicode, '-frames:v', '1', 'test_unicode.jpg'])
