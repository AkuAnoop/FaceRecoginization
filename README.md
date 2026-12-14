# Face ID for Mac

Face recognition sign-in for macOS, written in Python, modeled on the enroll, scan and match steps that Face ID uses on iPhone.

<!-- Add a screenshot here, for example: ![Face ID overlay](screenshot.png) -->

## What it does

- **Enroll:** captures 10 frames of your face from the Mac's camera and turns each one into a face embedding (a list of numbers that describes the face) with the Facenet model.
- **Store securely:** encrypts the embeddings with Fernet and saves them in the macOS Keychain. Face images are never saved to disk.
- **Authenticate:** scans the camera for up to 15 seconds and compares each frame to the saved embeddings using cosine similarity. A match at 0.70 or higher signs you in.
- **Lockout:** after 5 failed attempts it locks for 30 seconds.
- **Overlay:** `face_id_ui.py` shows an iPhone-style Face ID animation near the top of the screen while scanning.
- **Reset:** deletes all saved face data from the Keychain.

## Tech

Python 3, OpenCV, DeepFace (Facenet), NumPy, keyring (macOS Keychain), cryptography (Fernet), Tkinter.

## Setup

Requires a Mac with a built-in camera and Python 3.

```
pip3 install -r requirements.txt
```

The first run downloads the Facenet model weights. macOS will ask for camera access the first time.

## Run

```
python3 face_id_recognition.py enroll   # set up your face
python3 face_id_recognition.py auth     # sign in (exit code 0 on success, 1 on failure)
python3 face_id_recognition.py reset    # delete saved face data

python3 face_id_ui.py enroll            # same, with the on-screen overlay
python3 face_id_ui.py auth
```

Settings such as the match threshold, number of enrollment frames and lockout time are at the top of `face_id_recognition.py`.

## Project structure

```
face_id_recognition.py   enrollment, secure storage, embedding, matching, lockout
face_id_ui.py            Tkinter overlay that shows the scan and result
requirements.txt         Python packages
```

## Limitations

- Uses the regular RGB camera, so it has no depth sensing like a real TrueDepth camera.
- The blink-based liveness check is a rough placeholder and is turned off by default (`LIVENESS_BLINK_REQUIRED = False`), so a photo could fool it.
- The lockout count resets each time the program starts.

## Planned next

- Real blink detection using eye landmarks, so liveness can be turned on.
- Keep the failure count and lockout in the Keychain so they last between runs.
- Test accuracy at different thresholds and record false accepts and false rejects.
- Support more than one enrolled person.
- Run as a menu bar app that can approve an action on the Mac.
