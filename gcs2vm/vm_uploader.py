# vm_uploader.py
import os
import logging
import paramiko
import posixpath

class VMUploader:
    def __init__(self, user, ip, key_path, remote_folder):
        self.user = user
        self.ip = ip
        self.key_path = key_path
        # normalize for SFTP
        self.remote_folder = remote_folder.replace("\\", "/").rstrip("/")

    def _load_private_key(self):
        """
        Load a private key without requiring a passphrase.
        Supports RSA, ECDSA, and Ed25519.
        """
        key_types = (paramiko.RSAKey, paramiko.ECDSAKey, paramiko.Ed25519Key, paramiko.DSSKey)
        last_err = None
        for KeyCls in key_types:
            try:
                pkey = KeyCls.from_private_key_file(self.key_path, password=None)
                fp = pkey.get_fingerprint().hex()
                logging.info(f"🔑 Loaded key type={pkey.get_name()} fingerprint={fp}")
                return pkey
            except Exception as e:
                last_err = e
                continue
        raise ValueError(f"Unsupported or invalid SSH private key format: {last_err}")

    def _ensure_remote_dir(self, sftp, remote_dir: str):
        parts = remote_dir.strip("/").split("/")
        cur = ""
        for p in parts:
            cur = f"{cur}/{p}" if cur else f"/{p}"
            try:
                sftp.listdir(cur)
            except IOError:
                sftp.mkdir(cur)

    def upload(self, local_file, remote_name):
        remote_path = posixpath.join(self.remote_folder, remote_name)

        try:
            logging.info(f"🔐 Connecting to VM: {self.user}@{self.ip} with key {self.key_path}")
            pkey = self._load_private_key()

            ssh = paramiko.SSHClient()
            ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            ssh.connect(
                hostname=self.ip,
                username=self.user,
                pkey=pkey,
                allow_agent=False,   # use only our key
                look_for_keys=False, # don't search ~/.ssh
                timeout=20,
            )

            sftp = ssh.open_sftp()
            try:
                self._ensure_remote_dir(sftp, self.remote_folder)
                sftp.put(local_file, remote_path)
            finally:
                sftp.close()
                ssh.close()

            logging.info(f"✅ JSON uploaded to VM at: {remote_path}")
            return remote_path

        except FileNotFoundError as e:
            logging.error("❌ Local file not found: %s", e); raise
        except paramiko.AuthenticationException as e:
            logging.error("❌ SSH auth failed: %s", e); raise
        except paramiko.SSHException as e:
            logging.error("❌ SSH connection error: %s", e); raise
        except Exception as e:
            logging.error("⚠️ Unexpected SFTP error: %s", e); raise



