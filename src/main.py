#!/usr/bin/env python3

import sys
import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *
from math import cos, sin, pi, sqrt
from iballancingbot import IBalancingBot
from mpc import MPC  # Importujemy naszego nowego potwora sterującego!

print("<-------------------------------------------------------------->")
print("<--                    IBBOT simulator                       -->")
print("<-- (Now powered by Advanced Model Predictive Control!)      -->")
print("<-------------------------------------------------------------->\n")

print(" Page down : activate simulation")
print(" F1 : move backward")
print(" F2 : move forward")
print(" F3 : turn")
print(" F4 : stop motion")
print(" F5 : ON/OFF MPC correction")
print(" F6 : reset simulation")
print(" F7 : add pertubation (push the robot)")
print(" F8 : add pertubation (push the robot)")
print(" F9 : ON/OFF follow the robot")

# -- Programme variables --
ref_time, FPS = 0, 10
dt_ctrl = 1.0 / FPS  # Czas trwania jednej pętli sterowania (100ms)

CameraPosX, CameraPosY, CameraPosZ = 0.0, 3.0, 10.0
ViewUpX, ViewUpY, ViewUpZ = 0.0, 1.0, 0.0
CenterX, CenterY, CenterZ = 0.0, 0.0, 0.0
follow_robot = False

Theta, dtheta = 0.0, 2*pi/100.0
Radius = sqrt(CameraPosX**2 + CameraPosZ**2)

quadric = gluNewQuadric()
gluQuadricNormals(quadric, GLU_SMOOTH)

myBot = IBalancingBot()

# Zmienna na nasz nowy kontroler MPC
myMPC = None

posx = posz = 0
F = [0, 0]  # Nasze nowe wejścia F to teraz docelowe PRĘDKOŚCI KÓŁ (rad/s)
use_mpc = False

speed = 0
current_speed = 0
turn = 0
current_turn = 0


def initMPC():
    """ 
    Inicjalizacja kontrolera MPC.
    Tutaj dzieje się matematyczna magia - linearyzujemy wielkie równanie z SymPy!
    """
    global myMPC, myBot, dt_ctrl

    # Pobieramy fizyczne parametry robota
    Mb = myBot.Mb
    Mw = myBot.Mw
    d = myBot.d
    R = myBot.R
    Iwx = myBot.Iwx
    Iy = myBot.Iy
    g = myBot.g

    # Linearyzacja równania phipp wokół zera (sin(phi) -> phi, cos(phi) -> 1)
    DEN = 4*Iwx*R + 2*Iy*R + 2*Mb * \
        (R**3) + 4*Mb*(R**2)*d + 2*Mb*R*(d**2) + 4*Mw*(R**3)
    K_phi = (2 * Mb * R * d * g) / DEN
    K_u = (4*Iwx + 2*Mb*(R**2) + 2*Mb*R*d + 4*Mw*(R**2)) / DEN

    # Ciągła przestrzeń stanów (A_c, B_c)
    # Stany: [x, xp, phi, phip]
    A_c = np.array([
        [0, 1, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 0, K_phi, 0]
    ])
    B_c = np.array([0, 1, 0, -K_u])

    # Dyskretyzacja do czasu trwania pętli (dt_ctrl = 0.1s)
    A_d = np.eye(4) + A_c * dt_ctrl
    B_d = B_c * dt_ctrl

    # Tworzymy obiekt MPC (horyzont 10 kroków w przód)
    myMPC = MPC(A_d, B_d, N=10, dt=dt_ctrl)

    # Ustawiamy wagi: [pozycja_x, prędkość_x, kąt_phi, prękość_kątowa_phi]
    # Ignorujemy x (0.0), bo interesuje nas tylko prędkość i balans.
    # Ustawiamy gigantyczną wagę na kąt phi (100.0), bo to kwestia życia i śmierci!
    myMPC.setWeights([0.0, 1.0, 100.0, 5.0], R=0.1)
    print("\tMPC Initialized with exact robot physics.")


def correction():
    global myBot, F, myMPC, use_mpc
    global speed, turn

    if use_mpc and myMPC is not None:

        # Narzucamy stałą prędkość i stały skręt (np. koło o promieniu = speed/turn)
        target_speed = 1  # m/s do przodu
        turn = 0.5          # rad/s wokół własnej osi

        # Wektor stanu MPC: [pozycja_lokalna (ignorujemy), błąd_prędkości, kąt, prędk_kątowa]
        # MPC będzie pochylał robota tak, aby utrzymać target_speed
        state = np.array([0.0, myBot.xp - target_speed, myBot.phi, myBot.phip])

        xpp_in = myMPC.update(state)
        # ... reszta funkcji pozostaje bez zmian ...

        # 3. Całkujemy przyśpieszenie, aby dowiedzieć się, jaką liniową
        # prędkość robota chcemy mieć pod koniec tej klatki (dt = 0.1)
        xp_target = myBot.xp + xpp_in * dt_ctrl

        # 4. Kinematyka odwrotna układu różnicowego z poprawką na opadanie.
        # To realizuje i balans osi X, i zadane skręcanie (turn)
        psip_target = turn
        omega_R = xp_target / myBot.R - myBot.phip + \
            (myBot.L * psip_target) / (2 * myBot.R)
        omega_L = xp_target / myBot.R - myBot.phip - \
            (myBot.L * psip_target) / (2 * myBot.R)

        # Podajemy te docelowe prędkości kół (rad/s) do silnika
        F = [omega_L, omega_R]
    else:
        F = [0, 0]


def animation():
    global ref_time, FPS, F, posx, posz, myBot, dt_ctrl
    delta_t = 0.001

    if glutGet(GLUT_ELAPSED_TIME)-ref_time > (dt_ctrl)*1000:
        # Pętla fizyki działa 100 razy na klatkę (100 * 0.001s = 0.1s)
        dst = 0
        for i in range(0, 100):
            myBot.dynamics(delta_t, F)
            dst = (myBot.xp * delta_t)
            posx += dst*cos(myBot.psi)
            posz += (-dst*sin(myBot.psi))

        # Obliczamy nowe sterowanie raz na 100 milisekund (jak w prawdziwym bocie)
        correction()
        glutPostRedisplay()
        ref_time = glutGet(GLUT_ELAPSED_TIME)

# ... (Reszta funkcji rysujących: drawGround, drawIBot, drawWheels, drawWheel, drawBase, drawPendulum - pozostają bez zmian)


def drawGround():
    nb_rows, nb_cols = 20, 20
    for r in range(0, nb_rows):
        for c in range(0, nb_cols):
            if (r % 2 and not c % 2 or not r % 2 and c % 2):
                glColor3d(0.3, 0.3, 0.3)
            else:
                glColor3d(0.1, 0.1, 0.1)
            glBegin(GL_QUADS)
            glVertex3f(c-nb_cols/2, 0, r-nb_rows/2)
            glVertex3f(c-nb_cols/2+1, 0, r-nb_rows/2)
            glVertex3f(c-nb_cols/2+1, 0, r-nb_rows/2+1)
            glVertex3f(c-nb_cols/2, 0, r-nb_rows/2+1)
            glEnd()


def drawIBot(ibot):
    global myBot
    drawWheels(ibot.d_dstw, ibot.d_widthw, ibot.d_rw)
    drawBase(ibot.d_dstw, ibot.d_widthp)
    drawPendulum(ibot.d_heightp, ibot.d_widthp, ibot.d_centerp)


def drawWheels(dst_wheels, width_wheel, radius_wheel):
    global quadric
    glPushMatrix()
    glTranslatef(0, 0, -dst_wheels/2)
    drawWheel(radius_wheel/2, width_wheel)
    glPopMatrix()
    glPushMatrix()
    glTranslatef(0, 0, dst_wheels/2)
    drawWheel(radius_wheel/2, width_wheel)
    glPopMatrix()


def drawWheel(size, width):
    global quadric
    glPushMatrix()
    glColor3d(0.4, 0.4, 0.4)
    glTranslatef(0, 0, -width/2)
    gluCylinder(quadric, size, size, width, 32, 16)
    glPopMatrix()
    glPushMatrix()
    glColor3d(0.6, 0.6, 0.6)
    glTranslatef(0, 0, -width/2)
    gluDisk(quadric, 0, size, 32, 32)
    glPopMatrix()
    glPushMatrix()
    glColor3d(0.6, 0.6, 0.6)
    glTranslatef(0, 0, width/2)
    gluDisk(quadric, 0, size, 32, 32)
    glPopMatrix()


def drawBase(dst_wheels, radius_pipe):
    global quadric
    glPushMatrix()
    glColor3d(0.4, 0.4, 1)
    glTranslatef(0, 0, -dst_wheels/2)
    gluCylinder(quadric, radius_pipe/2, radius_pipe/2, dst_wheels, 32, 16)
    glPopMatrix()


def drawPendulum(height_pendulum, radius_pipe, center_pendulum):
    global quadric
    glPushMatrix()
    glColor3d(1, 0.4, 0.4)
    glRotatef(90, -1, 0, 0)
    gluCylinder(quadric, radius_pipe/2, radius_pipe/2, height_pendulum, 32, 16)
    glPopMatrix()
    glPushMatrix()
    glColor3d(0.4, 1, 0.4)
    glTranslatef(0, center_pendulum, 0)
    glutSolidSphere(radius_pipe, 32, 32)
    glPopMatrix()


def Displayfct():
    scaleCoeff = 10
    glClearColor(0, 0, 0, 0)
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    glFrustum(-1, 1, -1, 1, 1, 80.)

    global CameraPosX, CameraPosY, CameraPosZ, CenterX, CenterY, CenterZ, ViewUpX, ViewUpY, ViewUpZ
    global myBot, posx, posz, follow_robot

    if (follow_robot):
        CenterX = -posx*scaleCoeff
        CenterZ = -posz*scaleCoeff

    gluLookAt(CameraPosX, CameraPosY, CameraPosZ, CenterX,
              CenterY, CenterZ, ViewUpX, ViewUpY, ViewUpZ)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()

    glPushMatrix()
    glScalef(scaleCoeff, scaleCoeff, scaleCoeff)
    glTranslatef(0, -myBot.d_rw/2, 0)
    drawGround()
    glPopMatrix()

    glPushMatrix()
    glScalef(scaleCoeff, scaleCoeff, scaleCoeff)
    glTranslatef(-posx, 0, -posz)
    glRotatef(myBot.psi*180/pi, 0, 1, 0)
    glRotatef(myBot.phi*180/pi, 0, 0, 1)
    drawIBot(myBot)
    glPopMatrix()

    glutSwapBuffers()


def ReshapeFunc(w, h):
    glViewport(0, 0, w, h)


def rotate_camera(angle):
    global CameraPosX, CameraPosZ, Radius, Theta
    Theta += angle
    CameraPosZ = Radius*cos(Theta)
    CameraPosX = Radius*sin(Theta)
    return 0


def zoom_camera(factor):
    global CameraPosX, CameraPosY, CameraPosZ, Radius
    CameraPosX, CameraPosY, CameraPosZ = factor * \
        CameraPosX, factor*CameraPosY, factor*CameraPosZ
    Radius = sqrt(CameraPosX**2 + CameraPosZ**2)


def SpecialFunc(skey, x, y):
    global CameraPosY, Theta, dtheta
    global myBot, speed, use_mpc, turn
    global posx, posz, follow_robot

    if glutGetModifiers() == GLUT_ACTIVE_SHIFT:
        if skey == GLUT_KEY_UP:
            CameraPosY += 0.3
        if skey == GLUT_KEY_DOWN:
            CameraPosY -= 0.3
    else:
        if skey == GLUT_KEY_LEFT:
            rotate_camera(-dtheta)
        elif skey == GLUT_KEY_RIGHT:
            rotate_camera(dtheta)
        elif skey == GLUT_KEY_UP:
            zoom_camera(0.9)
        elif skey == GLUT_KEY_DOWN:
            zoom_camera(1.1)
        elif skey == GLUT_KEY_PAGE_DOWN:
            print("\tSimulation ON")
            glutIdleFunc(animation)
        elif skey == GLUT_KEY_PAGE_UP:
            print("\tSimulation PAUSE")
            glutIdleFunc(None)
        elif skey == GLUT_KEY_F1:
            speed = 0.5   # Przyspieszamy sterowanie dla testu MPC
        elif skey == GLUT_KEY_F2:
            speed = -0.5
        elif skey == GLUT_KEY_F3:
            turn = 1.0
        elif skey == GLUT_KEY_F4:
            speed = 0
            turn = 0
        elif skey == GLUT_KEY_F5:
            use_mpc = not (use_mpc)
            print("\tUsing MPC : " + str(use_mpc))
            if (use_mpc):
                initMPC()
        elif skey == GLUT_KEY_F6:
            posx = posz = 0
            myBot.initRobot()
            if (use_mpc):
                initMPC()
        elif skey == GLUT_KEY_F7:
            myBot.phi += (10*pi/180)
        elif skey == GLUT_KEY_F8:
            myBot.phi += (-20*pi/180)
        elif skey == GLUT_KEY_F9:
            follow_robot = not (follow_robot)
            print("\tFollowing robot : " + str(follow_robot))
    glutPostRedisplay()
    return 0


glutInit(sys.argv)
glutInitWindowPosition(100, 100)
glutInitWindowSize(600, 600)
glutInitDisplayMode(GLUT_RGBA | GLUT_DOUBLE | GLUT_DEPTH)
glutCreateWindow(b"IBBot simulator (MPC)")

glClearColor(0.0, 0.0, 0.0, 0.0)
glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
glEnable(GL_DEPTH_TEST)

glutDisplayFunc(Displayfct)
glutReshapeFunc(ReshapeFunc)
glutSpecialFunc(SpecialFunc)

glutMainLoop()
