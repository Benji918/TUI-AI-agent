Output demo/demo.gif
Require uv
Require ffmpeg
Require ttyd
Set Shell "bash"
Set FontSize 18
Set Width 1200
Set Height 750
Set TypingSpeed 50ms

Hide
Type "uv run main.py --demo"
Enter
Wait+Screen /Daymark/
Show

Sleep 3s
Type "create a meeting tuesday 7pm and a task to clean the house"
Sleep 500ms
Enter
Wait+Screen /Calendar wants to create/
Sleep 2s
Type "1"
Wait+Screen /Tasks wants to create/
Sleep 2s
Type "1"
Wait+Screen /Both are in/
Sleep 9s
