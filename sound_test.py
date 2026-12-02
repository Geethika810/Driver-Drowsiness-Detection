import winsound

print("Starting alarm test...")

for i in range(5):
    winsound.Beep(1000, 500)
    winsound.Beep(1500, 500)

print("Alarm test finished.")