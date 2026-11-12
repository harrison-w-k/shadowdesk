See [AGENTS.md](AGENTS.md). The full design is in [SPEC.md](SPEC.md).
## IMPORTANT: Sound Notification

After finishing responding to my request or running a command, run this command to notify me by sound:

```bash
powershell.exe -NoProfile -c "(New-Object Media.SoundPlayer 'C:\Windows\Media\tada.wav').PlaySync()"
```