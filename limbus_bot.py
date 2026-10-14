# dm_me.py
import os
from pathlib import Path
import discord
from dotenv import load_dotenv

# Load .env from the same folder as this script (or set env vars directly)
load_dotenv(Path(__file__).parent / ".env")

TOKEN = "YOUR OWN BOT TOKEN"           # bot token
TARGET_USER_ID = os.getenv("TARGET_USER_ID")     # e.g. 123456789012345678  (recommended)
TARGET_USERNAME = os.getenv("TARGET_USERNAME", "YOUR OWN USERNAME")  # fallback search

def send_me(message: str):
    """
    Send a Discord DM to you.
    - Uses TARGET_USER_ID if set
    - Otherwise searches mutual guilds for TARGET_USERNAME
    """
    if not TOKEN:
        raise RuntimeError("Set DISCORD_TOKEN in .env or environment.")

    # One-shot client that logs in, sends DM, and exits
    intents = discord.Intents.default()
    intents.members = True  # only used if we have to search by username
    class OneShot(discord.Client):
        async def on_ready(self):
            try:
                user = None
                # Prefer numeric ID (no extra intents needed)
                if TARGET_USER_ID:
                    user = await self.fetch_user(int(TARGET_USER_ID))
                else:
                    # Fallback: search by username across mutual guilds
                    target_lower = TARGET_USERNAME.lower()
                    for guild in self.guilds:
                        async for member in guild.fetch_members(limit=None):
                            # match either global_name or username
                            if (member.global_name and member.global_name.lower() == target_lower) or \
                               (member.name and member.name.lower() == target_lower):
                                user = member
                                break
                        if user:
                            break

                if not user:
                    print("❌ Could not resolve target user. Set TARGET_USER_ID or check username.")
                else:
                    await user.send(message)
                    print(f"✅ DM sent to {user} ({user.id})")
            except discord.Forbidden:
                print("🚫 Cannot DM the user (privacy settings or no shared server).")
            except Exception as e:
                print("❌ DM failed:", e)
            finally:
                await self.close()

    OneShot(intents=intents).run(TOKEN)


# quick manual test
if __name__ == "__main__":
    send_me("Limbus_company finished !")
