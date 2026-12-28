"""Standalone face preview: no robot hardware, network, or TTS required."""
import argparse
import time

import pygame
from robot_face import FaceAnimator, draw_face, preview_expression
from speech_animation import mouth_open, mouth_timeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audio', help='Optional local audio file supported by Pygame')
    args = parser.parse_args()
    pygame.init()
    screen = pygame.display.set_mode((1000, 600), pygame.RESIZABLE)
    pygame.display.set_caption('TERI face preview — arrows: gaze, 1/2/3: eye, R: idle, space: mouth, Esc: quit')
    animator = FaceAnimator()
    clock = pygame.time.Clock()
    gaze_x = gaze_y = 0.0
    selected = 'both'
    manual_mouth = False
    preview_started = time.monotonic()
    current_expression = None
    timeline = []
    channel = None
    started = 0.0
    if args.audio:
        sound = pygame.mixer.Sound(args.audio)
        timeline = mouth_timeline(sound.get_raw(), *pygame.mixer.get_init())
        channel = sound.play()
        started = time.monotonic()
        if channel is None:
            raise RuntimeError('No mixer channel available')
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                    selected = {pygame.K_1: 'left', pygame.K_2: 'right', pygame.K_3: 'both'}[event.key]
                elif event.key == pygame.K_r:
                    animator.clear_gaze()
                    gaze_x = gaze_y = 0.0
                elif event.key == pygame.K_SPACE:
                    manual_mouth = not manual_mouth
                elif event.key in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN):
                    gaze_x += {pygame.K_LEFT: -0.2, pygame.K_RIGHT: 0.2}.get(event.key, 0)
                    gaze_y += {pygame.K_UP: -0.2, pygame.K_DOWN: 0.2}.get(event.key, 0)
                    gaze_x = max(-1, min(1, gaze_x))
                    gaze_y = max(-1, min(1, gaze_y))
                    animator.set_gaze(gaze_x, gaze_y, eye=selected)
        # Four seconds per expression, including the one-shot eye roll.
        expression = preview_expression(time.monotonic() - preview_started)
        if expression != current_expression:
            animator.set_expression(expression)
            current_expression = expression
            pygame.display.set_caption(
                f'TERI preview: {expression} | arrows: gaze, 1/2/3: eye, R: idle, space: mouth, Esc: quit')
        speaking = bool(channel and channel.get_busy() and mouth_open(timeline, time.monotonic() - started))
        draw_face(screen, animator, speaking if args.audio else manual_mouth)
        pygame.display.flip()
        clock.tick(30)
    pygame.quit()


if __name__ == '__main__':
    main()
