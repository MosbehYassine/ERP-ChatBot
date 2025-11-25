import { CanActivateFn } from '@angular/router';
import { inject } from '@angular/core';
import { AuthService } from '../services/auth';
import { Router } from '@angular/router';
import { Observable, of } from 'rxjs';
import { switchMap } from 'rxjs/operators';

export const authGuard: CanActivateFn = (route, state) => {
  const authService = inject(AuthService);
  const router = inject(Router);

  const token = authService.getAccessToken();

  if (token && !authService.isTokenExpired(token)) {
    return true; // Token valide
  }

  // Si le token est absent ou expiré → tenter de le rafraîchir
  return authService.refreshAccessToken().pipe(
    switchMap((newToken) => {
      if (newToken) {
        return of(true);
      } else {
        router.navigate(['/login']);
        return of(false);
      }
    })
  );
};
