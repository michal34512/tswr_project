import numpy as np
from scipy.optimize import minimize


class MPC:
    """
    Model Predictive Control (MPC) dla dwukołowego robota balansującego
    """

    def __init__(self, A, B, N=10, dt=0.01):
        # Macierze modelu dynamiki (przestrzeń stanów: x_nowe = A*x + B*u)
        self.A = np.array(A)
        self.B = np.array(B)

        # Horyzont predykcji (na ile kroków w przód robot "przewiduje" przyszłość)
        self.N = N
        self.dt = dt

        # Wagi funkcji kosztu (odpowiednik Kp, Ki, Kd w PID)
        # Zakładamy wektor stanu: [x, x_dot, phi, phi_dot]
        # Q to wagi dla stanów (jak bardzo chcemy, by dany stan wynosił 0)
        self.Q = np.diag([
            0.0,    # Pozycja x (zazwyczaj nas nie obchodzi, byle stał)
            0.5,    # Prędkość x_dot (chcemy, by się zatrzymał)
            # Kąt pochylenia phi (KRYTYCZNE - mocno karzemy za wychylenie!)
            50.0,
            1.0     # Prędkość pochylenia phi_dot (tłumienie drgań)
        ])

        # R to waga dla sygnału sterującego u (jak bardzo oszczędzamy silniki)
        self.R = 0.1

        # Ograniczenia TWARDE (Hard constraints) na wejście sterujące u (przyśpieszenie xpp)
        self.u_min = -8.0  # Max przyśpieszenie do tyłu [m/s^2]
        self.u_max = 8.0   # Max przyśpieszenie do przodu [m/s^2]

        # Pamięć ostatniego sterowania (używana jako punkt startowy optymalizatora)
        self.last_u_seq = np.zeros(self.N)

    def _cost_function(self, u_sequence, x0):
        """
        Funkcja kosztu obliczająca "karę" za daną sekwencję ruchów u.
        Solwer będzie szukał takiego u_sequence, dla którego ta wartość jest najmniejsza.
        """
        cost = 0
        x = x0.copy()

        for i in range(self.N):
            u = u_sequence[i]

            # 1. Symulacja modelu krok w przód (x_{k+1} = A*x_k + B*u_k)
            x = self.A @ x + self.B * u

            # 2. Kara za błąd stanu (x^T * Q * x) i zużycie energii (u^T * R * u)
            cost += x.T @ self.Q @ x + u * self.R * u

            # 3. MIĘKKIE OGRANICZENIA (Soft constraints) dla kąta phi
            # Jeśli wyobrażony kąt przekracza np. 15 stopni (0.26 rad), dodajemy ogromną karę
            if abs(x[2]) > 0.26:
                cost += 10000.0 * (abs(x[2]) - 0.26)**2

        return cost

    def update(self, current_state):
        """
        Oblicza optymalne sterowanie dla obecnego wektora stanu: [x, x_dot, phi, phi_dot]
        """
        x0 = np.array(current_state)

        # Definiujemy granice dla solwera (nasze silniki krokowe mają swoje limity)
        bounds = [(self.u_min, self.u_max) for _ in range(self.N)]

        # Uruchamiamy solwer (metoda SLSQP świetnie radzi sobie z ograniczeniami)
        # Używamy last_u_seq jako punktu startowego (warm-start) dla szybkości obliczeń
        result = minimize(
            self._cost_function,
            self.last_u_seq,
            args=(x0,),
            method='SLSQP',
            bounds=bounds,
            # parametry dla lepszej wydajności
            options={'maxiter': 50, 'ftol': 1e-3}
        )

        if result.success:
            self.last_u_seq = result.x
        else:
            # Jeśli optymalizator polegnie (np. robot już niechybnie upada),
            # ratujemy się ostatnio wyliczonym przyśpieszeniem przesuniętym o krok
            self.last_u_seq = np.roll(self.last_u_seq, -1)
            self.last_u_seq[-1] = 0.0

        # Zgodnie z teorią MPC, aplikujemy tylko PIERWSZY element z całej przemyślanej sekwencji
        optimal_u = self.last_u_seq[0]

        return optimal_u

    def setWeights(self, Q_diag, R):
        """ Pozwala na strojenie MPC w locie """
        self.Q = np.diag(Q_diag)
        self.R = R
