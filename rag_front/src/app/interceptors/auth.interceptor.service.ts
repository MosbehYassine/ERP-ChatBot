import { Injectable } from '@angular/core';
import {
  HttpEvent, HttpHandler, HttpInterceptor, HttpRequest, HttpErrorResponse
} from '@angular/common/http';
import { Observable, throwError } from 'rxjs';
import { AuthService } from '../services/auth';
import { catchError, switchMap } from 'rxjs/operators';

@Injectable()
export class AuthInterceptorService implements HttpInterceptor {

  constructor(private authService: AuthService) {}

  intercept(request: HttpRequest<any>, next: HttpHandler): Observable<HttpEvent<any>> {
    // Ne pas ajouter de token pour signup/login
    if (request.url.includes('/signup/') || request.url.includes('/login/')) {
      return next.handle(request);
    }

    const accessToken = this.authService.getAccessToken();

    if (accessToken) {
      request = request.clone({
        setHeaders: { Authorization: `Bearer ${accessToken}` }
      });
    }

    return next.handle(request).pipe(
      catchError((error: HttpErrorResponse) => {
        // ⚠️ Si erreur 401 → essayer refresh token
        if (error.status === 401 && this.authService.getRefreshToken()) {
          return this.authService.refreshAccessToken().pipe(
            switchMap((newAccess) => {
              if (newAccess) {
                const clonedRequest = request.clone({
                  setHeaders: { Authorization: `Bearer ${newAccess}` }
                });
                return next.handle(clonedRequest);
              }
              return throwError(() => error);
            })
          );
        }
        return throwError(() => error);
      })
    );
  }
}
