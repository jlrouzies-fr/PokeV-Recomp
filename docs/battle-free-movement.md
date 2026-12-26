# Wild battle trainer movement

This experimental feature targets Pokémon Scarlet 4.0.0. It is off by default. Use your own game files and a separate save for testing. The feature has no dependency on a mod pack or a graphics branch.

## Launch

Set SCARLET_WALK to 2 in the environment of the game process. For example, from PowerShell in the folder containing the built executable, run

~~~powershell
$env:SCARLET_WALK = '2'
.\PokeV-Recomp.exe --play --game-slot scarlet
~~~

Remove the variable or set it to 0 before restarting to disable the feature.

## Controls

Release the left stick on entry. Once the opening transition finishes, tilt it to walk or push farther to run. The right stick orbits the trainer. Hold ZL for a closer view. Use the D-pad and A/B to choose moves while walking. The party, bag, battle information and ball picker take over the stick when open. Release the stick before walking again.

The camera follows the trainer, so the Pokémon may leave the frame. The movement limit tapers from 11 to 13 game units around the encounter. Use the Run command to leave. Foliage and character labels can obscure the view.

## Scope and tests

The runtime checks the battle UI and five script signatures before enabling field movement. It sends a one-time field animation request and leaves contact resolution to the game. The script changes are in memory. Exit restores the edited instructions if they still match the expected replacements.

Only ordinary outdoor wild battles have been tested. Avoid online play. Mounted, story, water, raid and double battles are unverified. The last change to movement timing on entry has CPU test coverage only. Catch and escape behavior with field animations still needs in-game confirmation.

The standalone CPU fixture in tests/battle_movement.c includes the implementation directly. Compile it using the runtime include paths and compiler settings from the Makefile. For example, on a host with development dependencies on the include path, run

~~~sh
cc -std=c11 -fno-strict-aliasing -Iruntime tests/battle_movement.c -lm -o battle-movement-test
./battle-movement-test
~~~

It exercises script signature mismatches, interruption and restoration, stick handoff, the movement boundary and camera geometry. It does not require game assets.
